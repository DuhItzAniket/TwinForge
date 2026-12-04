"""RobotController: a port of ``loop()`` in firmware/HexapodMain/HexapodMain.ino.

The same pipeline runs at 50 Hz:

    radio -> IMU -> sensors (IR debounce, battery filter) -> failsafes
    -> state machine (OFF / STANDING_UP / ACTIVE / SITTING_DOWN / LOWBATT_LOCK)
    -> MANUAL heading hold  or  AUTONOMOUS FORWARD / TURN / BACKUP
    -> heading PID -> optional levelling PI -> gait -> IK -> joint targets

Differences from the firmware are limited to I/O: the radio packet comes in
as a :class:`Command`, the IR pins as booleans, the battery ADC as a voltage,
and the joint angles go out as an (n, dof) array instead of PWM pulses. The
blocking ``powerUpServos()`` (one servo every STAGGER_MS) is emulated across
ticks; while it runs the "loop" is blocked exactly like on the Mega.

Simulation-only additions: ``heading_pid_enabled`` (False = PID output forced
to 0, i.e. HDG_KP = HDG_KI = HDG_KD = 0 as in the tuning doc), and a status
dict for telemetry.
"""
from __future__ import annotations

import copy
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from .config import RobotConfig
from .gait import GaitGenerator
from .kinematics import LegGeom, clamp_to_limits, ik, neutral_foot
from .pid import PID

# RobotState / AutoState, same numbering and names as the firmware
S_OFF, S_STANDING_UP, S_ACTIVE, S_SITTING_DOWN, S_LOWBATT_LOCK = range(5)
STATE_NAMES = ["OFF", "STAND_UP", "ACTIVE", "SIT_DOWN", "LOWBATT"]
A_FORWARD, A_TURN, A_BACKUP = range(3)
AUTO_NAMES = ["FWD", "TURN", "BACKUP"]


@dataclass
class Command:
    """Mirror of the radio ControlPacket (RemoteController -> hexapod).

    lx, ly, rx, ry: joysticks, -100..100 (ly = forward, lx = strafe right,
    rx = turn right). pot1 = speed, pot2 = body height (0..255).
    auto = MODE toggle (AUTONOMOUS), armed = ARM toggle.
    link = False simulates a lost packet (radio loss).
    """
    lx: float = 0.0
    ly: float = 0.0
    rx: float = 0.0
    ry: float = 0.0
    pot1: float = 128.0
    pot2: float = 128.0
    auto: bool = False
    armed: bool = False
    link: bool = True

    def copy(self) -> "Command":
        return copy.copy(self)


class RobotController:
    """Firmware loop() port. Call :meth:`tick` once per control period."""

    def __init__(self, cfg: RobotConfig, legs: Sequence[LegGeom]):
        self.cfg = cfg
        self.legs: List[LegGeom] = list(legs)
        self.n = len(self.legs)
        self.dof = cfg.dof_per_leg
        self.gait = GaitGenerator(cfg, self.legs)
        h = cfg.pid_heading
        lv = cfg.leveling
        self.heading_pid = PID(h.kp, h.ki, h.kd, cfg.gait.wz_max_dps, h.i_max)
        self.roll_pid = PID(lv.kp, lv.ki, lv.kd, lv.max_deg, lv.max_deg)
        self.pitch_pid = PID(lv.kp, lv.ki, lv.kd, lv.max_deg, lv.max_deg)
        self.heading_pid_enabled = True
        self.leveling_enabled = bool(lv.enabled)

        self.state = S_OFF
        self.auto_state = A_FORWARD
        self.auto_mode = False
        self.prev_auto_mode = False
        self.heading_target = 0.0
        self.auto_timer = 0.0
        self.settle_timer: Optional[float] = None      # firmware: settleTimer == 0 means "not started"

        self.rc = Command()                             # last good packet
        self.last_packet_t: Optional[float] = None
        self.link_ok = False
        self.armed_latched = False

        self.ir_cnt = [0, 0]
        self.obst_l = self.obst_r = False

        self.vbat = 0.0
        self.low_batt_since: Optional[float] = None
        self.low_batt = False

        self.pose_blend = 0.0
        self.body_height = cfg.stance.height_mm
        self.lvl_roll_deg = self.lvl_pitch_deg = 0.0
        self.servos_on = False
        self.servo_enable = np.zeros(self.n * self.dof, dtype=bool)

        self.log_err = 0.0
        self.log_wz = 0.0
        self.vx = self.vy = self.wz = 0.0
        self.speed_scale = 0.0

        self.t = 0.0                                    # controller clock (millis()/1000)
        self._last_loop_t = 0.0
        self._block_until: Optional[float] = None       # powerUpServos() blocking
        self._block_start = 0.0
        self._block_dt = 0.0
        self._sit_targets = self._pose_targets(cfg.stance.sit_reach_mm, cfg.stance.sit_height_mm)
        self.targets = self._sit_targets.copy()
        self.feet = np.array([neutral_foot(cfg, L, cfg.stance.sit_reach_mm, cfg.stance.sit_height_mm)
                              for L in self.legs])
        self.events: List[Tuple[float, str]] = []
        self.manoeuvres = 0

    # ------------------------------------------------------------------
    @property
    def blocked(self) -> bool:
        """True while the emulated blocking powerUpServos() is running."""
        return self._block_until is not None

    @property
    def imu_dt_pending(self) -> float:
        return self.t - self._last_loop_t

    def _pose_targets(self, reach, height) -> np.ndarray:
        out = np.zeros((self.n, self.dof))
        for i, L in enumerate(self.legs):
            a, _ = ik(self.cfg, L, neutral_foot(self.cfg, L, reach, height))
            out[i] = a
        return clamp_to_limits(self.cfg, out)

    def _event(self, msg: str) -> None:
        self.events.append((round(self.t, 3), msg))

    # ------------------------------------------------------------------
    def tick(self, cmd: Command, imu, ir_flags: Sequence[bool], vbat: float, dt: float,
             imu_sample: Optional[Tuple[np.ndarray, np.ndarray]] = None) -> Tuple[np.ndarray, Dict]:
        """One firmware loop iteration.

        cmd: latest radio packet (cmd.link False = nothing received this tick).
        imu: a SimIMU. If ``imu_sample=(gyro_rad_s, accel_m_s2)`` is given the
             controller runs imuUpdate() itself with the true loop dt (needed to
             reproduce the dt after the blocking power-up); otherwise the caller
             must have updated ``imu`` already.
        ir_flags: raw IR outputs (True = obstacle), [left, right].
        vbat: battery voltage seen by the ADC.
        Returns (joint_targets_deg (n, dof), status dict).
        """
        self.t += dt
        if self._block_until is not None:
            return self._tick_blocked(cmd, imu)

        # loop timing: dt = now - lastUs (includes any time spent blocked)
        loop_dt = (self.t - self._last_loop_t) if self.cfg.safety.replicate_powerup_dt else dt
        if loop_dt <= 0:
            loop_dt = dt
        self._last_loop_t = self.t

        # ---- radioUpdate() ----
        if cmd.link:
            self.rc = cmd.copy()
            self.last_packet_t = self.t
        self.link_ok = self.last_packet_t is not None and \
            (self.t - self.last_packet_t) < self.cfg.safety.radio_timeout_s
        # ---- imuUpdate() ----
        if imu_sample is not None and imu.ok:
            imu.update(imu_sample[0], imu_sample[1], loop_dt)
        # ---- sensorsUpdate() ----
        self._sensors_update(ir_flags, vbat)
        return self._loop_body(imu, loop_dt)

    # ------------------------------------------------------------------
    def _sensors_update(self, ir_flags, vbat_in):
        irc = self.cfg.ir
        fl = [bool(ir_flags[0]) if len(ir_flags) > 0 else False,
              bool(ir_flags[1]) if len(ir_flags) > 1 else False]
        for k in range(2):
            self.ir_cnt[k] = min(self.ir_cnt[k] + 1, 250) if fl[k] else 0
        self.obst_l = self.ir_cnt[0] >= irc.debounce
        self.obst_r = self.ir_cnt[1] >= irc.debounce
        pc = self.cfg.power
        v_low = pc.cutoff_v_per_cell * pc.cells
        self.vbat = vbat_in if self.vbat == 0 else self.vbat + 0.05 * (vbat_in - self.vbat)
        if pc.present_v < self.vbat < v_low:
            if self.low_batt_since is None:
                self.low_batt_since = self.t
            if self.t - self.low_batt_since > pc.low_batt_s:
                if not self.low_batt:
                    self._event("LOW BATTERY latched")
                self.low_batt = True
        else:
            self.low_batt_since = None

    def _loop_body(self, imu, dt) -> Tuple[np.ndarray, Dict]:
        cfg = self.cfg
        # Failsafe: short link loss -> stop and keep standing; long loss -> sit down.
        if self.link_ok:
            self.armed_latched = bool(self.rc.armed)
        elif self.last_packet_t is None or self.t - self.last_packet_t > cfg.safety.link_sit_s:
            self.armed_latched = False
        arm_req = self.armed_latched and not self.low_batt
        self.auto_mode = self.link_ok and bool(self.rc.auto)
        if not self.link_ok:
            self.rc.lx = self.rc.ly = self.rc.rx = self.rc.ry = 0
        self.speed_scale = 0.3 + 0.7 * (self.rc.pot1 / 255.0)
        st = cfg.stance
        target_h = st.height_min_mm + (st.height_max_mm - st.height_min_mm) * (self.rc.pot2 / 255.0)
        self.body_height += 0.05 * (target_h - self.body_height)

        vx = vy = wz = 0.0
        s = self.state
        if s == S_OFF:
            if arm_req:
                self._start_powerup()
                # the rest of this iteration runs when powerUpServos() returns
                return self._result(imu)
        elif s == S_STANDING_UP:
            self.pose_blend += dt / st.pose_time_s
            if self.pose_blend >= 1:
                self.pose_blend = 1.0
                self.state = S_ACTIVE
                self.heading_target = imu.yaw
                self.heading_pid.reset()
                self._event("ACTIVE")
            if not arm_req:
                self.state = S_SITTING_DOWN
        elif s == S_ACTIVE:
            if not arm_req:
                self.state = S_SITTING_DOWN
                self._event("SIT_DOWN (disarmed / failsafe)")
            else:
                if self.auto_mode != self.prev_auto_mode:          # mode switch -> clean start
                    self.heading_target = imu.yaw
                    self.heading_pid.reset()
                    self.auto_state = A_FORWARD
                    self._event("mode -> " + ("AUTO" if self.auto_mode else "MANUAL"))
                if self.auto_mode:
                    vx, vy, wz = self._auto_behaviour(imu, dt)
                else:
                    vx, vy, wz = self._manual_control(imu, dt)
                if not imu.ok and self.auto_mode:
                    wz = 0.0
        elif s == S_SITTING_DOWN:
            if not self.gait.is_moving() and self.gait.lift_scale <= 0:   # finish steps first
                self.pose_blend -= dt / st.pose_time_s
                if self.pose_blend <= 0:
                    self.pose_blend = 0.0
                    self._power_down()
                    self.state = S_LOWBATT_LOCK if self.low_batt else S_OFF
                    self._event(STATE_NAMES[self.state])
            if arm_req and self.pose_blend > 0:
                self.state = S_STANDING_UP
        # S_LOWBATT_LOCK: stays here until reset
        return self._finish_iteration(imu, dt, vx, vy, wz)

    def _finish_iteration(self, imu, dt, vx, vy, wz):
        cfg = self.cfg
        if self.low_batt and self.state in (S_ACTIVE, S_STANDING_UP):
            self.state = S_SITTING_DOWN
        self.prev_auto_mode = self.auto_mode
        # Optional body levelling PID (roll/pitch -> foot height correction)
        if self.leveling_enabled and imu.ok and self.state == S_ACTIVE:
            self.lvl_roll_deg = self.roll_pid.update(-imu.roll, imu.roll, dt)
            self.lvl_pitch_deg = self.pitch_pid.update(-imu.pitch, imu.pitch, dt)
        else:
            self.lvl_roll_deg = self.lvl_pitch_deg = 0.0
            self.roll_pid.reset()
            self.pitch_pid.reset()
        self.vx, self.vy, self.wz = vx, vy, wz
        if self.servos_on:
            feet = self.gait.update(dt, vx, vy, wz, self.pose_blend, self.body_height,
                                    self.lvl_roll_deg, self.lvl_pitch_deg)
            self.feet = feet
            tg = np.zeros((self.n, self.dof))
            for i, L in enumerate(self.legs):
                tg[i], _ = ik(cfg, L, feet[i])
            self.targets = clamp_to_limits(cfg, tg)           # writeJoint() constrain
        self.log_wz = wz
        return self._result(imu)

    # ------------------------------------------------------------------
    def _auto_behaviour(self, imu, dt):
        a = self.cfg.autonomy
        vy = 0.0
        vx = 0.0
        if self.auto_state == A_FORWARD:
            vx = a.speed_mm_s * self.speed_scale
            if self.obst_l and self.obst_r:
                self.auto_state = A_BACKUP
                self.auto_timer = self.t
                self.manoeuvres += 1
                self._event("IR both -> BACKUP")
            elif self.obst_l:
                self.heading_target -= a.turn_angle_deg
                self.auto_state = A_TURN
                self.auto_timer = self.t
                self.settle_timer = None
                self.manoeuvres += 1
                self._event(f"IR left -> TURN to {self.heading_target:.0f}")
            elif self.obst_r:
                self.heading_target += a.turn_angle_deg
                self.auto_state = A_TURN
                self.auto_timer = self.t
                self.settle_timer = None
                self.manoeuvres += 1
                self._event(f"IR right -> TURN to {self.heading_target:.0f}")
        elif self.auto_state == A_TURN:
            vx = 0.0
            err = self.heading_target - imu.yaw
            if abs(err) < a.turn_tol_deg:
                if self.settle_timer is None:
                    self.settle_timer = self.t
                if self.t - self.settle_timer > a.settle_s:
                    self.auto_state = A_FORWARD
                    self.heading_pid.reset()
                    self._event("turn done")
            else:
                self.settle_timer = None
            if self.t - self.auto_timer > a.timeout_s:
                self.auto_state = A_FORWARD
                self.heading_target = imu.yaw
                self.heading_pid.reset()
                self._event("turn TIMEOUT")
        elif self.auto_state == A_BACKUP:
            vx = -a.backup_speed_frac * a.speed_mm_s * self.speed_scale
            if self.t - self.auto_timer > a.backup_s:
                self.heading_target -= a.backup_turn_deg       # turn right after backing up
                self.auto_state = A_TURN
                self.auto_timer = self.t
                self.settle_timer = None
                self._event(f"backup done -> TURN to {self.heading_target:.0f}")
        err = self.heading_target - imu.yaw
        out = self.heading_pid.update(err, imu.yaw, dt)        # IMU heading PID
        wz = out if self.heading_pid_enabled else 0.0
        self.log_err = err
        return vx, vy, wz

    def _manual_control(self, imu, dt):
        g = self.cfg.gait
        vmax = g.vmax_mm_s(self.n)
        vx = self.rc.ly / 100.0 * vmax * self.speed_scale
        vy = -self.rc.lx / 100.0 * vmax * self.speed_scale          # stick right = move right (-Y)
        turn_cmd = -self.rc.rx / 100.0 * g.wz_max_dps                # stick right = turn right (CW)
        translating = abs(vx) > 3 or abs(vy) > 3
        if abs(turn_cmd) > 1.0 or not translating:
            wz = turn_cmd                     # pilot is steering (or standing still)
            self.heading_target = imu.yaw     # remember heading for when they let go
            self.heading_pid.reset()
            self.log_err = 0.0
        else:
            err = self.heading_target - imu.yaw   # heading hold: walk straight
            out = self.heading_pid.update(err, imu.yaw, dt)
            wz = out if self.heading_pid_enabled else 0.0
            self.log_err = err
        return vx, vy, wz

    # ------------------------------------------------------------------
    def _start_powerup(self):
        """powerUpServos(): all off, then each servo to the sit pose, STAGGER_MS apart."""
        self.servo_enable[:] = False
        self.targets = self._sit_targets.copy()
        self._block_start = self.t
        self._block_until = self.t + self.n * self.dof * self.cfg.safety.stagger_s
        self.servo_enable[0] = True
        self._event("ARM -> staggered servo power-up")

    def _tick_blocked(self, cmd, imu):
        k = int((self.t - self._block_start) / self.cfg.safety.stagger_s + 1e-9) + 1
        self.servo_enable[: min(k, self.servo_enable.size)] = True
        if self.t + 1e-9 >= self._block_until:
            # powerUpServos() returns: finish the iteration that called it
            self._block_until = None
            self.servo_enable[:] = True
            self.servos_on = True
            self.pose_blend = 0.0
            self.state = S_STANDING_UP
            self._event("STAND_UP")
            dt0 = self.cfg.control_dt
            return self._finish_iteration(imu, dt0, 0.0, 0.0, 0.0)
        return self._result(imu)

    def _power_down(self):
        self.servo_enable[:] = False
        self.servos_on = False

    # ------------------------------------------------------------------
    def _result(self, imu) -> Tuple[np.ndarray, Dict]:
        status = {
            "state": self.state,
            "state_name": STATE_NAMES[self.state],
            "auto_mode": self.auto_mode,
            "mode": "AUTO" if self.auto_mode else "MAN",
            "auto_state": self.auto_state,
            "auto_name": AUTO_NAMES[self.auto_state],
            "yaw": imu.yaw,
            "roll": imu.roll,
            "pitch": imu.pitch,
            "target": self.heading_target,
            "err": self.log_err,
            "wz_cmd": self.log_wz,
            "vx": self.vx,
            "vy": self.vy,
            "obst_l": self.obst_l,
            "obst_r": self.obst_r,
            "vbat": self.vbat,
            "link_ok": self.link_ok,
            "low_batt": self.low_batt,
            "armed": self.armed_latched,
            "pose_blend": self.pose_blend,
            "body_height": self.body_height,
            "servos_on": self.servos_on,
            "servo_enable": self.servo_enable.copy(),
            "blocked": self.blocked,
            "lift_scale": self.gait.lift_scale,
            "phase": self.gait.phase,
            "pid_enabled": self.heading_pid_enabled,
            "pid_p": self.heading_pid.p_term,
            "pid_i": self.heading_pid.i_term,
            "pid_d": self.heading_pid.d_term,
            "lvl_roll": self.lvl_roll_deg,
            "lvl_pitch": self.lvl_pitch_deg,
            "manoeuvres": self.manoeuvres,
        }
        return self.targets, status

    def set_heading_gains(self, kp=None, ki=None, kd=None, i_max=None) -> None:
        """Live-update the heading PID gains (Studio / autotune)."""
        self.heading_pid.set_gains(kp, ki, kd, i_max)

"""HexapodSim: physics stepping, sensors, power, logging and headless runs.

Quick start::

    from hexapod_twin.simulation import HexapodSim, policies
    sim = HexapodSim(scenario="flat")             # real robot config by default
    log = sim.run(20.0, policies.walk_forward(ly=100, pot1=255, start=5.0))
    print(log.x[-1], log.yaw_true[-1])
    log.to_csv("walk.csv")

Timeline of a run: :meth:`reset` places the robot on its belly with the servos
off, lets it settle (``cfg.sim.settle_s``), then runs the IMU gyro-bias
calibration while the robot is still (``cfg.imu.calib_s``, like imuInit()).
After that the policy can ARM the robot: the staggered servo power-up
(18 x 60 ms) lifts it into the sit pose, then it stands up over 2 s.

Every :meth:`step` advances one control period (1/control_hz) = 10 physics
steps by default, and returns a :class:`Telemetry`.
"""
from __future__ import annotations

import copy
import csv
import math
import time
from dataclasses import dataclass, field, fields
from typing import Callable, Dict, List, Optional, Sequence

import mujoco
import numpy as np

from .config import RobotConfig
from .controller import (A_TURN, AUTO_NAMES, STATE_NAMES, S_ACTIVE, Command,
                         RobotController)
from .imu import SimIMU
from .kinematics import leg_layout
from .model_builder import ModelInfo, build_model
from .power import PowerModel
from .servo import ServoBank

RAD2DEG = 180.0 / math.pi


@dataclass
class Telemetry:
    """One control-period sample. Angles in deg, positions in m, currents in A."""
    t: float = 0.0
    state: str = "OFF"
    state_id: int = 0
    mode: str = "MAN"
    auto_state: str = "FWD"
    yaw_est: float = 0.0
    yaw_true: float = 0.0
    target: float = 0.0
    err: float = 0.0
    wz_cmd: float = 0.0
    roll_est: float = 0.0
    pitch_est: float = 0.0
    roll_true: float = 0.0
    pitch_true: float = 0.0
    irL: bool = False                 # debounced obstacle flags (firmware obstL/obstR)
    irR: bool = False
    irL_raw: bool = False
    irR_raw: bool = False
    ir_dist_mm: float = -1.0          # nearest IR hit (any ray), -1 = nothing in range
    irL_dist_mm: float = -1.0
    irR_dist_mm: float = -1.0
    x: float = 0.0
    y: float = 0.0
    z: float = 0.0
    heading_world: float = 0.0
    path_len: float = 0.0
    vx_cmd: float = 0.0
    speed: float = 0.0                # horizontal speed of the torso (m/s)
    servo_current_a: float = 0.0
    battery_current_a: float = 0.0
    vbat: float = 0.0                 # battery terminal voltage (true)
    vbat_filt: float = 0.0            # firmware's filtered ADC value
    soc: float = 0.0
    buck_limited: bool = False
    max_util: float = 0.0
    link: bool = True
    armed: bool = False
    pid_enabled: bool = True
    body_height_cmd: float = 0.0      # mm, commanded (coxa plane above the feet)
    torso_ground_contact: bool = False
    obstacle_contacts: int = 0        # robot geoms touching obstacles/walls this tick
    body_obstacle_contacts: int = 0   # torso shell touching obstacles/walls this tick
    contact_episodes: int = 0         # cumulative robot<->obstacle contact episodes
    joint_torques: np.ndarray = field(default_factory=lambda: np.zeros(0))
    joint_pos_deg: np.ndarray = field(default_factory=lambda: np.zeros(0))
    joint_target_deg: np.ndarray = field(default_factory=lambda: np.zeros(0))
    servo_currents: np.ndarray = field(default_factory=lambda: np.zeros(0))
    foot_contacts: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=bool))
    manoeuvres: int = 0


_ARRAY_FIELDS = ("joint_torques", "joint_pos_deg", "joint_target_deg", "servo_currents", "foot_contacts")


class Log:
    """Run log: one numpy array per Telemetry field (``log.yaw_true``, ``log["x"]``).
    Array fields (joint torques etc.) are 2-D (samples, n)."""

    def __init__(self, samples: List[Telemetry], events=None, meta=None):
        self.n = len(samples)
        self.events = list(events or [])
        self.meta = dict(meta or {})
        self._d: Dict[str, np.ndarray] = {}
        for f in fields(Telemetry):
            vals = [getattr(s, f.name) for s in samples]
            if f.name in _ARRAY_FIELDS:
                self._d[f.name] = np.array(vals) if vals else np.zeros((0, 0))
            else:
                self._d[f.name] = np.array(vals)

    def __getattr__(self, k):
        d = self.__dict__.get("_d")
        if d is not None and k in d:
            return d[k]
        raise AttributeError(k)

    def __getitem__(self, k):
        return self._d[k]

    def __len__(self):
        return self.n

    def keys(self):
        return list(self._d.keys())

    def to_dict(self) -> Dict[str, np.ndarray]:
        return dict(self._d)

    def to_csv(self, path) -> None:
        """Scalar fields only, plus per-joint torque columns."""
        scal = [k for k in self._d if k not in _ARRAY_FIELDS]
        tq = self._d.get("joint_torques")
        ncol = tq.shape[1] if tq is not None and tq.ndim == 2 else 0
        with open(path, "w", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh)
            w.writerow(scal + [f"tau_{i}" for i in range(ncol)])
            for r in range(self.n):
                row = [self._d[k][r] for k in scal]
                row = [f"{v:.5g}" if isinstance(v, (float, np.floating)) else v for v in row]
                if ncol:
                    row += [f"{v:.4f}" for v in tq[r]]
                w.writerow(row)

    @staticmethod
    def concat(logs: Sequence["Log"]) -> "Log":
        out = Log([])
        out._d = {k: np.concatenate([lg._d[k] for lg in logs if lg.n]) for k in logs[0]._d} if logs else {}
        out.n = sum(lg.n for lg in logs)
        out.events = [e for lg in logs for e in lg.events]
        return out


class HexapodSim:
    """Physics digital twin of the robot described by ``cfg``.

    Attributes of interest: ``model``, ``data``, ``info`` (ModelInfo),
    ``controller`` (RobotController), ``imu``, ``servos``, ``power``, ``t``.
    """

    def __init__(self, cfg: Optional[RobotConfig] = None, scenario: str = "arena", seed: int = 0,
                 model_seed: Optional[int] = None):
        self.cfg = cfg.copy() if cfg is not None else RobotConfig.default()
        if (getattr(self.cfg, "hardware", None) or {}).get("systems"):    # systems layer: actuator datasheet
            from .systems.actuator_db import configure_actuator
            self.cfg = configure_actuator(self.cfg)
        self.scenario = scenario
        self.seed = seed
        self.model, self.info = build_model(self.cfg, scenario, seed if model_seed is None else model_seed)
        self.data = mujoco.MjData(self.model)
        self.legs = leg_layout(self.cfg)
        self._kp = self.info.kp.copy()
        self._geom_robot = np.zeros(self.model.ngeom, dtype=bool)
        self._geom_robot[self.info.robot_geom_ids] = True
        self._geom_torso = np.zeros(self.model.ngeom, dtype=bool)
        self._geom_torso[[g for g in self.info.robot_geom_ids
                          if self.model.geom_bodyid[g] == self.info.torso_body_id]] = True
        self._geom_obst = np.zeros(self.model.ngeom, dtype=bool)
        self._geom_obst[self.info.obstacle_geom_ids + self.info.wall_geom_ids] = True
        self._geom_obst_only = np.zeros(self.model.ngeom, dtype=bool)
        self._geom_obst_only[[g for g in self.info.obstacle_geom_ids
                              if not (mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_GEOM, g) or "").startswith(("bump", "ramp", "plateau"))]
                             + self.info.wall_geom_ids] = True
        # FLOOR geoms (legacy: the single "floor"; worlds: terrain/ground geoms, see ModelInfo.floor_geom_ids)
        self._geom_floor = np.zeros(self.model.ngeom, dtype=bool)
        fl = list(getattr(self.info, "floor_geom_ids", None) or [])
        if not fl and self.info.floor_geom_id >= 0:
            fl = [self.info.floor_geom_id]
        self._geom_floor[fl] = True
        # world description (hexapod_twin.worlds.WorldSpec) for world scenarios, else None
        self.world = None
        if getattr(self.info, "world_id", ""):
            from . import worlds
            self.world = worlds.build(self.info.world_id, self.cfg, seed if model_seed is None else model_seed)
        self._servo_power = True
        self._ray_group = np.array([1, 0, 0, 0, 0, 0], dtype=np.uint8)   # world geoms only
        self._geomid = np.zeros(1, dtype=np.int32)
        self.wall_time = 0.0
        self.reset()

    # ==================================================================
    def reset(self, seed: Optional[int] = None) -> None:
        """Robot on its belly, servos off -> settle -> IMU calibration (still)."""
        if seed is not None:
            self.seed = seed
        cfg, m, d, info = self.cfg, self.model, self.data, self.info
        self.rng = np.random.default_rng(self.seed)
        self._servo_power = True               # a reset is a fresh robot: servo rail on
        self._servo_mask = None                # per-servo cut (systems: burnt winding); None = all allowed
        mujoco.mj_resetData(m, d)
        sx, sy, sz = info.spawn_pos
        yaw = info.spawn_yaw
        if info.root_qpos_adr >= 0:
            a = info.root_qpos_adr
            d.qpos[a:a + 3] = (sx, sy, sz)
            d.qpos[a + 3:a + 7] = (math.cos(yaw / 2), 0, 0, math.sin(yaw / 2))
        d.qpos[info.qpos_flat] = info.rest_qpos_joints
        self.controller = RobotController(cfg, self.legs)
        self.imu = SimIMU(cfg, self.rng)
        self.servos = ServoBank(cfg, self.legs, self.rng)
        self.power = PowerModel(cfg)
        self._enabled_applied = np.ones(info.act_flat.size, dtype=bool)
        self._apply_enable(np.zeros(info.act_flat.size, dtype=bool))
        self.servos.sync_positions(d.qpos[info.qpos_flat])
        d.ctrl[info.act_flat] = d.qpos[info.qpos_flat]
        mujoco.mj_forward(m, d)
        self._push = None
        self.t = 0.0
        self.path_len = 0.0
        self._last_xy = d.xpos[info.torso_body_id][:2].copy()
        self._yaw_prev = None
        self._yaw_unwrap = 0.0
        self._yaw0 = None
        self._episodes = 0
        self._in_contact = False
        self._no_contact_ticks = 0
        self.last_cmd = Command()
        self.last_tel: Optional[Telemetry] = None
        self._gyro_acc = np.zeros(3)
        self._accel_acc = np.zeros(3)
        self._nacc = 0
        self.ir_hits: List[List[float]] = []
        # ---- settle with the servos off ----
        n_settle = int(round(cfg.sim.settle_s / cfg.physics_dt))
        for _ in range(n_settle):
            self.servos.sync_positions(d.qpos[info.qpos_flat])
            mujoco.mj_step(m, d)
        # ---- imuInit(): gyro bias calibration while still ----
        n_cal = max(1, int(round(cfg.imu.calib_s / cfg.physics_dt)))
        samples = []
        acc = np.zeros(3)
        for _ in range(n_cal):
            mujoco.mj_step(m, d)
            samples.append(self._gyro().copy())
            acc += self._accel()
        self.imu.calibrate(samples, acc / n_cal)
        self.t = d.time
        self._yaw0 = None
        self._update_yaw_true()
        self.boot_time = self.t
        self.controller.t = self.t            # controller clock = sim time (events in sim time)
        self.controller._last_loop_t = self.t
        self.servos.sync_positions(d.qpos[info.qpos_flat])
        self.last_tel = self._telemetry(self.controller._result(self.imu)[1], np.zeros(info.act_flat.size),
                                        np.zeros(info.act_flat.size), 0, 0, False, self._read_ir_raw())
        # Mk2 simulated sensor suite (observational only; None when cfg.sensors is empty)
        if getattr(self, "sensors", None) is not None:
            self.sensors.close()
        self.sensors = None
        if cfg.sensors:
            from .sensors.suite import SensorSuite
            self.sensors = SensorSuite(self, cfg.sensors)
        # engineering-physics layer (actuators / power system / thermal); None unless hardware["systems"]
        self.systems = None
        if (getattr(cfg, "hardware", None) or {}).get("systems"):
            from .systems.robot_systems import RobotSystems
            self.systems = RobotSystems(self)

    # ==================================================================
    def _gyro(self) -> np.ndarray:
        a = self.info.gyro_adr
        return self.data.sensordata[a:a + 3]

    def _accel(self) -> np.ndarray:
        a = self.info.accel_adr
        return self.data.sensordata[a:a + 3]

    def _apply_enable(self, en: np.ndarray) -> None:
        """Turn individual servo actuators on/off (off = limp, zero gain)."""
        if np.array_equal(en, self._enabled_applied):
            return
        m = self.model
        ids = self.info.act_flat
        kp = np.where(en, self._kp, 0.0)
        m.actuator_gainprm[ids, 0] = kp
        m.actuator_biasprm[ids, 1] = -kp
        self._enabled_applied = en.copy()

    def _quat(self) -> np.ndarray:
        a = self.info.quat_adr
        return self.data.sensordata[a:a + 4]

    def _update_yaw_true(self) -> float:
        w, x, y, z = self._quat()
        yaw = math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
        if self._yaw_prev is None:
            self._yaw_prev = yaw
            self._yaw_unwrap = yaw
        dy = (yaw - self._yaw_prev + math.pi) % (2 * math.pi) - math.pi
        self._yaw_unwrap += dy
        self._yaw_prev = yaw
        if self._yaw0 is None:
            self._yaw0 = self._yaw_unwrap
        return (self._yaw_unwrap - self._yaw0) * RAD2DEG

    def roll_pitch_true(self):
        w, x, y, z = self._quat()
        roll = math.atan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y))
        pitch = -math.asin(max(-1.0, min(1.0, 2 * (w * y - z * x))))   # nose up = +
        return roll * RAD2DEG, pitch * RAD2DEG

    # ------------------------------------------------------------------
    def _read_ir_raw(self):
        """Cast the IR rays (world geoms only). Returns (flags[2], dist_mm[2]) and
        stores per-ray hits in ``self.ir_hits`` for drawing."""
        m, d, info = self.model, self.data, self.info
        flags, dists = [], []
        self.ir_hits = []
        for k, rays in enumerate(info.ir_ray_site_ids):
            rng_m = info.ir_range_m[k]
            best = -1.0
            hits = []
            for sid in rays:
                p = d.site_xpos[sid]
                v = d.site_xmat[sid].reshape(3, 3)[:, 2]
                dist = mujoco.mj_ray(m, d, p, v, self._ray_group, 1, -1, self._geomid)
                hits.append(dist)
                if dist >= 0 and (best < 0 or dist < best):
                    best = dist
            self.ir_hits.append(hits)
            flags.append(0 <= best < rng_m)
            dists.append(best * 1000 if best >= 0 else -1.0)
        while len(flags) < 2:
            flags.append(False)
            dists.append(-1.0)
        return flags, dists

    def ir_rays(self):
        """For drawing: list of (start_xyz, end_xyz, detected) per ray, in world m.
        Rays end at the hit point or at the sensor range."""
        out = []
        d, info = self.data, self.info
        for k, rays in enumerate(info.ir_ray_site_ids):
            rng_m = info.ir_range_m[k]
            hits = self.ir_hits[k] if k < len(self.ir_hits) else [-1] * len(rays)
            for sid, h in zip(rays, hits):
                p = d.site_xpos[sid].copy()
                v = d.site_xmat[sid].reshape(3, 3)[:, 2]
                det = 0 <= h < rng_m
                L = h if det else rng_m
                out.append((p, p + v * L, bool(det)))
        return out

    # ==================================================================
    def push(self, force_xyz_N=(0, 0, 0), torque_xyz_Nm=(0, 0, 0), duration_s: float = 0.2) -> None:
        """Apply an external force/torque (world frame) to the torso for duration_s."""
        steps = max(1, int(round(duration_s / self.cfg.physics_dt)))
        self._push = [np.array(force_xyz_N, float), np.array(torque_xyz_Nm, float), steps]

    def set_pid_enabled(self, on: bool) -> None:
        self.controller.heading_pid_enabled = bool(on)

    def set_servo_power(self, on: bool) -> None:
        """Connect / cut the 6 V servo rail (e.g. the buck converter failed).

        With the rail off every servo goes limp (zero torque, zero current) whatever the
        controller commands, so the robot collapses; the controller and IMU keep running.
        Turning it back on re-enables the servos the controller wants enabled, starting from
        their current positions. :meth:`reset` restores power."""
        self._servo_power = bool(on)

    @property
    def servo_power(self) -> bool:
        return self._servo_power

    def set_servo_enabled(self, idx: int, on: bool) -> None:
        """Allow / cut one servo (e.g. a burnt winding): a cut servo is limp whatever the controller
        commands. :meth:`reset` allows all servos again."""
        if self._servo_mask is None:
            self._servo_mask = np.ones(self.info.act_flat.size, dtype=bool)
        self._servo_mask[int(idx)] = bool(on)

    # ==================================================================
    def step(self, cmd: Optional[Command] = None) -> Telemetry:
        """Advance one control period with radio command ``cmd``."""
        cfg, m, d, info = self.cfg, self.model, self.data, self.info
        cmd = cmd if cmd is not None else self.last_cmd
        self.last_cmd = cmd
        dt = cfg.control_dt
        nsub = cfg.substeps
        # ---- sensors at the start of the loop ----
        if self._nacc and cfg.sim.gyro_average:
            gyro = self._gyro_acc / self._nacc
            accel = self._accel_acc / self._nacc
        else:
            gyro = self._gyro().copy()
            accel = self._accel().copy()
        ir_flags, ir_d = self._read_ir_raw()
        vadc = self.power.state.v_batt
        vadc = round(vadc / 3.0 * 1023 / 5.0) * 5.0 / 1023 * 3.0            # 10-bit ADC via /3 divider
        targets, status = self.controller.tick(cmd, self.imu, ir_flags, vadc, dt, imu_sample=(gyro, accel))
        # ---- servos ----
        en = status["servo_enable"]
        if not self._servo_power:
            en = np.zeros_like(en)
        if self._servo_mask is not None:
            en = en & self._servo_mask
            self.servos.enabled &= self._servo_mask
        newly = en & ~self.servos.enabled
        if newly.any():
            q = d.qpos[info.qpos_flat]
            for i in np.nonzero(newly)[0]:
                self.servos.enable(int(i), float(q[i]))
        if not en.any() and self.servos.enabled.any():
            self.servos.disable_all()
        self._apply_enable(en)
        self.servos.command(targets)
        # ---- physics ----
        self._gyro_acc[:] = 0
        self._accel_acc[:] = 0
        self._nacc = 0
        tau_abs = np.zeros(info.act_flat.size)
        tau_peak = np.zeros(info.act_flat.size)
        tau_sum = np.zeros(info.act_flat.size)
        for _ in range(nsub):
            if not en.all():
                self.servos.sync_positions(d.qpos[info.qpos_flat])
            d.ctrl[info.act_flat] = self.servos.substep(cfg.physics_dt)
            if self._push is not None:
                d.xfrc_applied[info.torso_body_id, :3] = self._push[0]
                d.xfrc_applied[info.torso_body_id, 3:] = self._push[1]
                self._push[2] -= 1
            mujoco.mj_step(m, d)
            if self._push is not None and self._push[2] <= 0:
                d.xfrc_applied[info.torso_body_id, :] = 0
                self._push = None
            f = d.actuator_force[info.act_flat]
            af = np.abs(f)
            tau_abs += af
            tau_sum += f
            np.maximum(tau_peak, af, out=tau_peak)
            self._gyro_acc += self._gyro()
            self._accel_acc += self._accel()
            self._nacc += 1
        tau_abs /= nsub
        tau_sum /= nsub
        self.t = d.time
        # ---- power ----
        currents = self.servos.currents(tau_abs)
        ps = self.power.update(float(currents.sum()), dt)
        # ---- contacts ----
        n_obst, n_body, torso_ground = self._contacts()
        if n_obst > 0:
            if not self._in_contact:
                self._episodes += 1
            self._in_contact = True
            self._no_contact_ticks = 0
        else:
            self._no_contact_ticks += 1
            if self._no_contact_ticks * dt >= 0.5:
                self._in_contact = False
        xy = d.xpos[info.torso_body_id][:2]
        self.path_len += float(np.linalg.norm(xy - self._last_xy))
        self._last_xy = xy.copy()
        tel = self._telemetry(status, tau_sum, currents, n_obst, n_body, torso_ground, (ir_flags, ir_d),
                              tau_peak=tau_peak, ps=ps)
        self.last_tel = tel
        if self.sensors is not None:
            self.sensors.update(self.t)
        if self.systems is not None:
            self.systems.step(dt)
        return tel

    def _contacts(self):
        d = self.data
        nc = d.ncon
        if nc == 0:
            return 0, 0, False
        g = d.contact.geom[:nc]
        g1, g2 = g[:, 0], g[:, 1]
        r1, r2 = self._geom_robot[g1], self._geom_robot[g2]
        o1, o2 = self._geom_obst_only[g1], self._geom_obst_only[g2]
        t1, t2 = self._geom_torso[g1], self._geom_torso[g2]
        obst = (r1 & o2) | (r2 & o1)
        body = (t1 & o2) | (t2 & o1)
        f1, f2 = self._geom_floor[g1], self._geom_floor[g2]
        tg = (t1 & f2) | (t2 & f1)
        return int(obst.sum()), int(body.sum()), bool(tg.any())

    def _telemetry(self, st, tau, currents, n_obst, n_body, torso_ground, ir, tau_peak=None, ps=None) -> Telemetry:
        d, info, cfg = self.data, self.info, self.cfg
        ir_flags, ir_d = ir
        ps = ps or self.power.state
        roll_t, pitch_t = self.roll_pitch_true()
        yaw_t = self._update_yaw_true()
        p = d.xpos[info.torso_body_id]
        speed = 0.0
        if info.root_qvel_adr >= 0:
            a = info.root_qvel_adr
            speed = float(np.hypot(d.qvel[a], d.qvel[a + 1]))
        touch = d.sensordata[info.foot_touch_adr] > 1e-6
        util = 0.0 if tau_peak is None else float(np.max(self.servos.utilisation(tau_peak)))
        valid = [x for x in ir_d if x >= 0]
        w, qx, qy, qz = self._quat()
        heading = math.degrees(math.atan2(2 * (w * qz + qx * qy), 1 - 2 * (qy * qy + qz * qz)))
        return Telemetry(
            t=float(self.t), state=st["state_name"], state_id=int(st["state"]), mode=st["mode"],
            auto_state=st["auto_name"], yaw_est=float(st["yaw"]), yaw_true=float(yaw_t),
            target=float(st["target"]), err=float(st["err"]), wz_cmd=float(st["wz_cmd"]),
            roll_est=float(st["roll"]), pitch_est=float(st["pitch"]), roll_true=roll_t, pitch_true=pitch_t,
            irL=bool(st["obst_l"]), irR=bool(st["obst_r"]), irL_raw=bool(ir_flags[0]), irR_raw=bool(ir_flags[1]),
            ir_dist_mm=float(min(valid)) if valid else -1.0,
            irL_dist_mm=float(ir_d[0]), irR_dist_mm=float(ir_d[1]),
            x=float(p[0]), y=float(p[1]), z=float(p[2]), heading_world=heading, path_len=self.path_len,
            vx_cmd=float(st["vx"]), speed=speed,
            servo_current_a=float(np.sum(currents)), battery_current_a=float(ps.i_batt),
            vbat=float(ps.v_batt), vbat_filt=float(st["vbat"]), soc=float(ps.soc), buck_limited=bool(ps.buck_limited),
            max_util=util, link=bool(st["link_ok"]), armed=bool(st["armed"]), pid_enabled=bool(st["pid_enabled"]),
            body_height_cmd=float(st["body_height"] * st["pose_blend"] + cfg.stance.sit_height_mm * (1 - st["pose_blend"])),
            torso_ground_contact=bool(torso_ground), obstacle_contacts=int(n_obst), body_obstacle_contacts=int(n_body),
            contact_episodes=int(self._episodes),
            joint_torques=np.array(tau, dtype=float), joint_pos_deg=np.degrees(d.qpos[info.qpos_flat]),
            joint_target_deg=np.array(self.controller.targets, dtype=float).reshape(-1),
            servo_currents=np.array(currents, dtype=float), foot_contacts=touch, manoeuvres=int(st["manoeuvres"]),
        )

    # ==================================================================
    def run(self, duration_s: float, policy: Optional[Callable] = None, every: int = 1,
            stop: Optional[Callable] = None) -> Log:
        """Run headless for ``duration_s`` simulated seconds.

        policy(t_since_start, last_telemetry) -> Command (default: armed, sticks centred).
        every: keep every n-th sample in the log. stop(tel) -> True ends the run early.
        """
        policy = policy or policies.stand()
        n = int(round(duration_s / self.cfg.control_dt))
        out: List[Telemetry] = []
        t0 = self.t
        w0 = time.perf_counter()
        ev0 = len(self.controller.events)
        tel = self.last_tel
        for k in range(n):
            cmd = policy(self.t - t0, tel)
            tel = self.step(cmd)
            if k % every == 0:
                out.append(tel)
            if stop is not None and stop(tel):
                break
        wall = time.perf_counter() - w0
        self.wall_time += wall
        sim_t = self.t - t0
        meta = {"wall_s": wall, "sim_s": sim_t, "rtf": sim_t / wall if wall > 0 else float("inf"),
                "scenario": self.scenario, "seed": self.seed}
        return Log(out, self.controller.events[ev0:], meta)

    def stand_up(self, timeout_s: float = 8.0, pot2: float = 128, extra_s: float = 0.5) -> Log:
        """Arm and run until the controller reaches ACTIVE (+ extra_s)."""
        cmd = Command(armed=True, pot1=128, pot2=pot2)
        lg1 = self.run(timeout_s, lambda t, tel: cmd, stop=lambda tel: tel.state_id == S_ACTIVE)
        lg2 = self.run(extra_s, lambda t, tel: cmd) if extra_s > 0 else None
        return Log.concat([lg1, lg2]) if lg2 is not None and lg2.n else lg1

    # ------------------------------------------------------------------
    def snapshot(self):
        """Full copy of the simulation state (for autotune / what-if runs)."""
        keep = {k: v for k, v in self.__dict__.items() if k not in ("model", "info", "cfg")}
        return copy.deepcopy(keep)

    def restore(self, snap) -> None:
        st = copy.deepcopy(snap)
        en = st.get("_enabled_applied")
        self.__dict__.update(st)
        # model actuator gains must match the restored enable mask
        self._enabled_applied = ~en
        self._apply_enable(en)

    def render(self, renderer, camera: str = "track", scene_option=None):
        """Render the current state with a mujoco.Renderer; returns an RGB array.
        By default the MuJoCo rangefinder rays are hidden (draw IR rays yourself
        with :meth:`ir_rays`)."""
        if scene_option is None:
            scene_option = default_scene_option()
        renderer.update_scene(self.data, camera=camera, scene_option=scene_option)
        return renderer.render()


def default_scene_option():
    """mjvOption with the MuJoCo rangefinder rays hidden."""
    opt = mujoco.MjvOption()
    opt.flags[mujoco.mjtVisFlag.mjVIS_RANGEFINDER] = 0
    return opt


# ======================================================================
# Ready-made policies (t is time since run() started)
# ======================================================================
class policies:
    """Factories returning policy(t, tel) -> Command."""

    @staticmethod
    def stand(pot2: float = 128):
        c = Command(armed=True, pot1=128, pot2=pot2)
        return lambda t, tel: c

    @staticmethod
    def walk_forward(ly: float = 100, pot1: float = 255, start: float = 0.0, pot2: float = 128,
                     lx: float = 0.0, rx: float = 0.0):
        """Stand (armed) until the controller is ACTIVE and ``start`` seconds
        have passed, then push the left stick."""
        idle = Command(armed=True, pot1=pot1, pot2=pot2)
        go = Command(ly=ly, lx=lx, rx=rx, armed=True, pot1=pot1, pot2=pot2)

        def pol(t, tel):
            if t >= start and tel is not None and tel.state_id == S_ACTIVE:
                return go
            return idle
        return pol

    @staticmethod
    def autonomous(pot1: float = 255, pot2: float = 128, start: float = 0.0):
        """Armed, MODE = AUTO (after ``start`` s once ACTIVE)."""
        idle = Command(armed=True, pot1=pot1, pot2=pot2)
        go = Command(armed=True, auto=True, pot1=pot1, pot2=pot2)

        def pol(t, tel):
            if t >= start and tel is not None and tel.state_id == S_ACTIVE:
                return go
            return idle
        return pol

    @staticmethod
    def sequence(steps):
        """steps: list of (t_start, Command); the latest started one is used."""
        steps = sorted(steps, key=lambda s: s[0])

        def pol(t, tel):
            c = steps[0][1]
            for ts, cm in steps:
                if t >= ts:
                    c = cm
            return c
        return pol


def turn_step(sim: HexapodSim, angle_deg: float = 60.0, duration_s: float = 8.0) -> Log:
    """Autonomous-mode heading step: puts the controller in A_TURN with the
    target ``angle_deg`` away (exactly what an IR trigger does) and logs the
    response. The robot must already be ACTIVE."""
    ctl = sim.controller
    cmd = Command(armed=True, auto=True, pot1=255, pot2=128)
    # enter AUTO cleanly first
    sim.step(cmd)
    ctl.heading_target = sim.imu.yaw + angle_deg
    ctl.auto_state = A_TURN
    ctl.auto_timer = ctl.t
    ctl.settle_timer = None
    ctl._event(f"turn step {angle_deg:+.0f} deg")
    return sim.run(duration_s, lambda t, tel: cmd)

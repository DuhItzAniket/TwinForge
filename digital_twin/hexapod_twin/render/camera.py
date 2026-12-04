"""Game-style camera rig producing a ``mujoco.MjvCamera`` (type FREE) every frame.

    rig = CameraRig(model, mode="chase", ground_height=spec.ground_height)
    cam = rig.update(dt, robot_xyz, robot_yaw, inputs={"mouse_drag": (dx, dy), "zoom": wheel})
    img = view.render(data, cam, fovy=rig.fovy)      # pass rig.fovy to project_points too

Modes: ``chase`` (behind/above, follows the heading with lag), ``orbit`` (free orbit
around the robot), ``top`` (north-up plan view), ``cinematic`` (slow automatic
orbit with gentle height/distance drift), ``fpv`` (gimballed camera on the robot's
nose, just above the IR boards, looking along the heading).

Every continuous quantity (look-at point, azimuth, elevation, distance) follows its
target through a critically damped spring (``smooth_damp``), so motion has no
overshoot and no jitter, and mode switches glide instead of cutting (except to and
from FPV, which cut). ``chase``/``orbit``/``cinematic`` never go below the terrain:
the line from the look-at point to the camera is sampled against
``ground_height(x, y)`` and the elevation is raised just enough to keep
``clearance`` metres of air under it.

``inputs`` (all optional, per frame):

* ``orbit_dx``, ``orbit_dy``: stick-style rates in -1..1 (right stick), turned into
  azimuth / elevation rates (``orbit_rate_deg``);
* ``mouse_drag``: ``(dx, dy)`` pixels dragged since the last frame
  (``mouse_deg_per_px``);
* ``zoom``: wheel clicks this frame (positive = closer); ``zoom_rate``: -1..1
  continuous zoom (positive = closer);
* ``reset``: True clears the user's orbit/zoom offsets.

In ``chase`` the user offsets relax back to the default framing after
``recenter_delay`` seconds without input; in ``orbit``/``top`` they persist.
"""
from __future__ import annotations

import math
from typing import Callable, Dict, Optional, Sequence

import mujoco
import numpy as np

MODES = ("chase", "orbit", "top", "cinematic", "fpv")
MODE_LABELS = {"chase": "Chase camera", "orbit": "Orbit camera", "top": "Top view",
               "cinematic": "Cinematic camera", "fpv": "FPV (robot nose)"}


def smooth_damp(cur, target, vel, smooth_time: float, dt: float, max_speed: float = math.inf):
    """Critically damped spring step (Game Programming Gems 4, ch. 1.10).

    Works on floats or numpy arrays. Returns ``(new_value, new_velocity)``.
    """
    smooth_time = max(1e-4, float(smooth_time))
    omega = 2.0 / smooth_time
    x = omega * dt
    exp = 1.0 / (1.0 + x + 0.48 * x * x + 0.235 * x * x * x)
    change = cur - target
    if math.isfinite(max_speed):
        max_change = max_speed * smooth_time
        if isinstance(change, np.ndarray):
            n = float(np.linalg.norm(change))
            if n > max_change:
                change = change * (max_change / n)
        else:
            change = max(-max_change, min(max_change, change))
    tgt = cur - change
    temp = (vel + omega * change) * dt
    vel = (vel - omega * temp) * exp
    out = tgt + (change + temp) * exp
    return out, vel


def _wrap180(a: float) -> float:
    return (a + 180.0) % 360.0 - 180.0


def _fwd(az_deg: float, el_deg: float) -> np.ndarray:
    a, e = math.radians(az_deg), math.radians(el_deg)
    return np.array([math.cos(e) * math.cos(a), math.cos(e) * math.sin(a), math.sin(e)])


class CameraRig:
    # default framing per mode: distance (m), elevation (deg), look-at height above
    # the robot origin (m), look-ahead along the heading (m)
    DEFAULTS = {
        "chase": dict(distance=0.95, elevation=-17.0, height=0.05, ahead=0.12),
        "orbit": dict(distance=1.25, elevation=-24.0, height=0.04, ahead=0.0),
        "top": dict(distance=3.2, elevation=-89.0, height=0.0, ahead=0.0),
        "cinematic": dict(distance=1.5, elevation=-19.0, height=0.05, ahead=0.0),
        "fpv": dict(distance=0.6, elevation=-7.0, height=0.0, ahead=0.0),
    }
    # spring smooth times (s)
    SMOOTH = {"lookat": 0.10, "az": 0.45, "el": 0.30, "dist": 0.30}

    def __init__(self, model: Optional[mujoco.MjModel] = None, mode: str = "chase",
                 ground_height: Optional[Callable[[float, float], float]] = None, *,
                 fpv_offset: Optional[Sequence[float]] = None, base_fovy: Optional[float] = None,
                 fpv_fovy: float = 72.0, clearance: float = 0.10):
        self.model = model
        self.ground_height = ground_height
        self.clearance = float(clearance)
        self.base_fovy = base_fovy
        self.fpv_fovy = float(fpv_fovy)
        self.orbit_rate_deg = (120.0, 70.0)      # deg/s at full stick (azimuth, elevation)
        self.mouse_deg_per_px = 0.30
        self.recenter_delay = 2.5
        self.max_az_speed = 140.0                # deg/s: the robot can spin ~250 deg/s in place
        self.camera = mujoco.MjvCamera()
        self.camera.type = mujoco.mjtCamera.mjCAMERA_FREE
        self.camera.trackbodyid = -1
        self.camera.fixedcamid = -1
        self.fpv_offset = np.asarray(fpv_offset if fpv_offset is not None
                                     else self._fpv_offset_from_model(model), dtype=float)
        self._mode = mode if mode in MODES else "chase"
        self._init = False
        self._t = 0.0
        self._idle = 1e9
        self.user_az = 0.0
        self.user_el = 0.0
        self.user_zoom = 1.0
        self._lookat = np.zeros(3)
        self._lookat_v = np.zeros(3)
        self._az = self._az_v = 0.0
        self._el = self._el_v = 0.0
        self._dist = self._dist_v = 1.0
        self._fpv_yaw = 0.0
        self._fpv_yaw_v = 0.0
        self._cine_az0 = 0.0
        self._az_orbit = 0.0
        self.ground_clamped = False

    # ------------------------------------------------------------------ setup
    @staticmethod
    def _fpv_offset_from_model(model) -> np.ndarray:
        """Nose position in the torso frame: just ahead of and above the IR boards."""
        x, z = 0.13, 0.010
        if model is not None:
            try:
                xs, zs = [], []
                for i in range(model.nsite):
                    nm = model.site(i).name
                    if nm.upper().startswith("IR_"):
                        xs.append(float(model.site_pos[i][0]))
                        zs.append(float(model.site_pos[i][2]))
                if xs:
                    x = max(xs) + 0.012          # 12 mm ahead of the emitters
                    z = max(zs) + 0.016          # board top is ~7 mm above the site
            except Exception:
                pass
        return np.array([x, 0.0, z])

    @property
    def mode(self) -> str:
        return self._mode

    @mode.setter
    def mode(self, m: str) -> None:
        self.set_mode(m)

    @property
    def label(self) -> str:
        return MODE_LABELS.get(self._mode, self._mode)

    @property
    def fovy(self) -> Optional[float]:
        """Vertical FOV to pass to ``view.render`` / ``project_points`` (None = model default)."""
        return self.fpv_fovy if self._mode == "fpv" else self.base_fovy

    def set_mode(self, m: str) -> None:
        if m not in MODES:
            raise ValueError(f"camera mode must be one of {MODES}")
        if m == self._mode:
            return
        cut = "fpv" in (m, self._mode)
        prev = self._mode
        self._mode = m
        if m == "cinematic":
            self._cine_az0 = self._az
            self._t = 0.0
        if m == "orbit":
            self._az_orbit = self._az + (self.user_az if prev == "chase" else 0.0)
            self.user_az = 0.0
        elif m == "top":
            self.user_az = 0.0
        if cut:
            self._init = False                    # snap on the next update

    def cycle(self) -> str:
        self.set_mode(MODES[(MODES.index(self._mode) + 1) % len(MODES)])
        return self._mode

    def reset(self) -> None:
        """Clear user offsets and snap to the default framing on the next update."""
        self.user_az = self.user_el = 0.0
        self.user_zoom = 1.0
        self._init = False

    # ----------------------------------------------------------------- update
    def _ground(self, x: float, y: float) -> Optional[float]:
        if self.ground_height is None:
            return None
        try:
            g = float(self.ground_height(float(x), float(y)))
            return g if math.isfinite(g) else None
        except Exception:
            return None

    def _targets(self, pos: np.ndarray, yaw_deg: float):
        D = self.DEFAULTS[self._mode]
        c, s = math.cos(math.radians(yaw_deg)), math.sin(math.radians(yaw_deg))
        look = pos + np.array([c * D["ahead"], s * D["ahead"], D["height"]])
        dist = D["distance"] * self.user_zoom
        if self._mode == "chase":
            az = yaw_deg + self.user_az
            el = D["elevation"] + self.user_el
        elif self._mode == "orbit":
            az = self._az_orbit
            el = D["elevation"] + self.user_el
        elif self._mode == "top":
            az = 90.0 + self.user_az             # +y (north) up on screen
            el = D["elevation"]
        else:                                    # cinematic
            t = self._t
            az = self._cine_az0 + 6.0 * t + self.user_az
            el = D["elevation"] + 5.0 * math.sin(0.23 * t) + self.user_el
            dist = (D["distance"] + 0.45 * math.sin(0.13 * t + 0.7)) * self.user_zoom
        return look, az, max(-89.5, min(-2.0, el)), max(0.3, min(14.0, dist))

    def update(self, dt: float, robot_pos_xyz, robot_yaw_rad: float,
               inputs: Optional[Dict] = None) -> mujoco.MjvCamera:
        dt = float(min(max(dt, 0.0), 0.1))
        pos = np.asarray(robot_pos_xyz, dtype=float).reshape(3)
        yaw_deg = math.degrees(float(robot_yaw_rad))
        self._apply_inputs(dt, inputs or {})
        self._t += dt
        if self._mode == "fpv":
            return self._update_fpv(dt, pos, yaw_deg)
        if not self._init and self._mode == "orbit":
            self._az_orbit = yaw_deg + 30.0
        look, az, el, dist = self._targets(pos, yaw_deg)
        if not self._init:
            self._lookat[:] = look
            self._lookat_v[:] = 0.0
            self._az, self._el, self._dist = az, el, dist
            self._az_v = self._el_v = self._dist_v = 0.0
            if self._mode == "cinematic":
                self._cine_az0 = az
            self._init = True
        else:
            self._lookat, self._lookat_v = smooth_damp(self._lookat, look, self._lookat_v,
                                                       self.SMOOTH["lookat"], dt)
            az_t = self._az + _wrap180(az - self._az)          # shortest way round
            self._az, self._az_v = smooth_damp(self._az, az_t, self._az_v, self.SMOOTH["az"], dt,
                                               self.max_az_speed)
            self._el, self._el_v = smooth_damp(self._el, el, self._el_v, self.SMOOTH["el"], dt)
            self._dist, self._dist_v = smooth_damp(self._dist, dist, self._dist_v, self.SMOOTH["dist"], dt)
        self._az = _wrap180(self._az)
        self._keep_above_ground()
        cam = self.camera
        cam.type = mujoco.mjtCamera.mjCAMERA_FREE
        cam.lookat[:] = self._lookat
        cam.azimuth = self._az
        cam.elevation = self._el
        cam.distance = self._dist
        return cam

    def _apply_inputs(self, dt: float, inp: Dict) -> None:
        daz = del_ = 0.0
        ox, oy = float(inp.get("orbit_dx", 0.0) or 0.0), float(inp.get("orbit_dy", 0.0) or 0.0)
        daz += ox * self.orbit_rate_deg[0] * dt
        del_ += oy * self.orbit_rate_deg[1] * dt
        drag = inp.get("mouse_drag")
        if drag is not None:
            daz -= float(drag[0]) * self.mouse_deg_per_px
            del_ -= float(drag[1]) * self.mouse_deg_per_px
        zoom = float(inp.get("zoom", 0.0) or 0.0)
        zr = float(inp.get("zoom_rate", 0.0) or 0.0)
        active = abs(daz) + abs(del_) > 1e-6 or zoom != 0.0 or abs(zr) > 1e-3
        if inp.get("reset"):
            self.user_az = self.user_el = 0.0
            self.user_zoom = 1.0
        if self._mode == "orbit":
            self._az_orbit += daz
        elif self._mode == "fpv":
            self.user_az = max(-75.0, min(75.0, self.user_az + daz))
        else:
            self.user_az += daz
        self.user_el = max(-60.0, min(40.0, self.user_el + del_))
        if self._mode != "fpv":
            self.user_zoom *= 0.88 ** zoom
            self.user_zoom *= math.exp(-1.6 * zr * dt)
            self.user_zoom = max(0.35, min(6.0, self.user_zoom))
        self._idle = 0.0 if active else self._idle + dt
        if self._mode in ("chase", "fpv") and self._idle > self.recenter_delay:
            k = math.exp(-dt / 0.9)
            self.user_az *= k
            self.user_el *= k
            if self._mode == "chase":
                self.user_zoom = 1.0 + (self.user_zoom - 1.0) * k

    def _keep_above_ground(self) -> None:
        self.ground_clamped = False
        if self.ground_height is None or self._mode == "top":
            return
        look = self._lookat
        el = self._el
        for _ in range(2):
            need = el
            f = _fwd(self._az, el)
            for t in (1.0, 0.8, 0.6, 0.4, 0.25):
                p = look - f * (self._dist * t)
                g = self._ground(p[0], p[1])
                if g is None:
                    continue
                clear = self.clearance * (0.4 + 0.6 * t)
                # camera-line height at fraction t: look_z - t*dist*sin(el)
                s = (look[2] - (g + clear)) / max(1e-6, t * self._dist)
                s = max(-1.0, min(1.0, s))
                need = min(need, math.degrees(math.asin(s)))
            if need >= el - 1e-6:
                break
            el = max(-89.0, need)
        if el < self._el - 1e-6:
            self._el = el
            self._el_v = min(self._el_v, 0.0)
            self.ground_clamped = True

    def _update_fpv(self, dt: float, pos: np.ndarray, yaw_deg: float) -> mujoco.MjvCamera:
        if not self._init:
            self._fpv_yaw = yaw_deg
            self._fpv_yaw_v = 0.0
            self._init = True
        else:
            tgt = self._fpv_yaw + _wrap180(yaw_deg - self._fpv_yaw)
            self._fpv_yaw, self._fpv_yaw_v = smooth_damp(self._fpv_yaw, tgt, self._fpv_yaw_v, 0.07, dt)
        yaw = math.radians(self._fpv_yaw)
        c, s = math.cos(yaw), math.sin(yaw)
        ox, oy, oz = self.fpv_offset
        eye = pos + np.array([c * ox - s * oy, s * ox + c * oy, oz])
        az = self._fpv_yaw + self.user_az
        el = max(-60.0, min(35.0, self.DEFAULTS["fpv"]["elevation"] + self.user_el))
        d = self.DEFAULTS["fpv"]["distance"]
        f = _fwd(az, el)
        cam = self.camera
        cam.type = mujoco.mjtCamera.mjCAMERA_FREE
        cam.lookat[:] = eye + f * d
        cam.distance = d
        cam.azimuth = _wrap180(az)
        cam.elevation = el
        # keep the spring state in sync so leaving FPV starts from a sane place
        self._lookat[:] = pos
        self._az, self._el, self._dist = cam.azimuth, -17.0, self.DEFAULTS["chase"]["distance"]
        return cam

    def eye_position(self) -> np.ndarray:
        """World position of the camera (for audio listener / panning)."""
        f = _fwd(self.camera.azimuth, self.camera.elevation)
        return np.asarray(self.camera.lookat, dtype=float) - f * float(self.camera.distance)

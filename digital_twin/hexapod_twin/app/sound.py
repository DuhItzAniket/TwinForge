"""Simulator sound glue: turns telemetry into calls on :class:`hexapod_twin.audio.AudioEngine`.

* **Footsteps.** A touchdown is a rising edge of ``Telemetry.foot_contacts[i]`` after
  the foot was in the air for at least ``MIN_AIR_TICKS`` control ticks (debounce: the
  rubber tips chatter for a tick or two when they land). Touchdowns that land within
  ``MERGE_S`` of each other (one tripod) are merged into one layered step of at most 3
  voices: the first at full strength, the others quieter. The surface comes from
  ``WorldSpec.surface_at`` at the foot's world xy, the pan from the foot's screen x and
  the strength from the walking speed. With a tripod gait that gives the light
  "da-da ... da-da" rhythm of a small six-legged robot, never a machine gun.
* **Servo loop** from ``servo_current_a`` (silent when the servo rail is off).
* **Bumps** on new contact episodes (``Telemetry.contact_episodes``), with the obstacle
  material from ``WorldSpec.geom_surface(geom name)``.
* **Events**: ARM / MODE / PID / IR detect / E-STOP / failure, plus UI sounds.

Every call is wrapped: sound must never take the simulator down.
"""
from __future__ import annotations

import logging
import math
from typing import Callable, List, Optional, Tuple

import numpy as np

log = logging.getLogger("hexapod_twin.app.sound")

MIN_AIR_TICKS = 3          # 60 ms in the air before a touchdown counts
MERGE_S = 0.09             # touchdowns closer than this (sim time) form one layered step
LAYER_GAINS = (1.0, 0.62, 0.45)


class SimSound:
    def __init__(self, settings=None, audio=None):
        self.audio = audio
        self.own = False
        if self.audio is None:
            try:
                from ..audio import AudioEngine
                self.audio = AudioEngine(settings)
                self.own = True
            except Exception as e:          # pragma: no cover - audio is optional
                log.warning("audio unavailable: %s", e)
                self.audio = None
        self.surface_at: Callable[[float, float], str] = lambda x, y: "concrete"
        self.geom_surface: Callable[[str], str] = lambda n: "rock"
        self._air: Optional[np.ndarray] = None
        self._prev: Optional[np.ndarray] = None
        self._pending: List[Tuple[float, float, float, float]] = []   # (t, x, y, z)
        self._episodes = 0
        self._ir_prev = False
        self._speed = 0.0
        self.steps_played = 0
        self.bumps_played = 0
        self.surfaces_played: dict = {}             # surface name -> footsteps played (smoke summary)
        self.enabled = True
        self.deferred: Optional[list] = None

    # ----------------------------------------------------------------- helpers
    def _call(self, name, *a, **k):
        if self.audio is None or not self.enabled:
            return None
        if self.deferred is not None:                 # physics worker thread: play later on the main thread
            self.deferred.append((name, a, k))
            return None
        return self._call_now(name, *a, **k)

    def begin_defer(self) -> None:
        """Queue sound calls (used while physics runs in a worker thread)."""
        self.deferred = []

    def flush(self) -> None:
        q, self.deferred = self.deferred, None
        for name, a, k in q or ():
            r = self._call_now(name, *a, **k)
            if r and name == "footstep":
                self.steps_played += 1
                if a:
                    self.surfaces_played[a[0]] = self.surfaces_played.get(a[0], 0) + 1
            elif r and name == "bump":
                self.bumps_played += 1

    def _call_now(self, name, *a, **k):
        if self.audio is None or not self.enabled:
            return None
        try:
            return getattr(self.audio, name)(*a, **k)
        except Exception as e:              # pragma: no cover
            log.debug("audio.%s failed: %s", name, e)
            return None

    @property
    def status(self) -> str:
        try:
            return self.audio.status if self.audio is not None else "no audio engine"
        except Exception:
            return "unknown"

    # ----------------------------------------------------------------- world
    def set_world(self, spec, scenario: str = "") -> None:
        if spec is not None:
            sa = getattr(spec, "surface_at", None)
            gs = getattr(spec, "geom_surface", None)
            self.surface_at = sa if callable(sa) else (lambda x, y: "grass")
            self.geom_surface = gs if callable(gs) else (lambda n: "rock")
            amb = getattr(spec, "ambient", None) or "meadow"
        else:   # legacy scenarios (flat / arena / terrain)
            self.surface_at = lambda x, y: "concrete"
            self.geom_surface = lambda n: "wood"
            amb = "lab"
        self._call("set_ambient", amb)
        self.reset_robot()

    def reset_robot(self) -> None:
        self._air = None
        self._prev = None
        self._pending.clear()
        self._episodes = 0
        self._ir_prev = False

    # ----------------------------------------------------------------- per tick
    def on_tick(self, tel, sim, foot_world_xyz: Optional[np.ndarray] = None) -> None:
        """Call after every control tick (sim time). Collects touchdowns; bumps; IR beep."""
        try:
            fc = np.asarray(getattr(tel, "foot_contacts", ()), bool)
            n = fc.size
            if n:
                if self._air is None or self._air.size != n:
                    self._air = np.zeros(n, int)
                    self._prev = fc.copy()
                rise = fc & ~self._prev
                ok = rise & (self._air >= MIN_AIR_TICKS)
                self._air = np.where(fc, 0, self._air + 1)
                self._prev = fc.copy()
                if ok.any() and foot_world_xyz is not None:
                    for i in np.nonzero(ok)[0]:
                        p = foot_world_xyz[i]
                        self._pending.append((float(tel.t), float(p[0]), float(p[1]), float(p[2])))
            self._speed = float(getattr(tel, "speed", 0.0))
            ep = int(getattr(tel, "contact_episodes", 0))
            if ep > self._episodes:
                self._episodes = ep
                self._bump(sim)
            elif ep < self._episodes:
                self._episodes = ep
        except Exception as e:                  # pragma: no cover
            log.debug("sound tick failed: %s", e)

    def _bump(self, sim) -> None:
        name = ""
        try:
            d, m = sim.data, sim.model
            robot = getattr(sim, "_geom_robot", None)
            for k in range(d.ncon):
                g1, g2 = int(d.contact.geom1[k]), int(d.contact.geom2[k])
                if robot is not None:
                    if robot[g1] and not robot[g2]:
                        g = g2
                    elif robot[g2] and not robot[g1]:
                        g = g1
                    else:
                        continue
                    if int(m.geom_group[g]) != 0:
                        continue
                    import mujoco
                    name = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, g) or ""
                    break
        except Exception:
            name = ""
        try:
            surf = self.geom_surface(name) if name else "rock"
        except Exception:
            surf = "rock"
        if self._call("bump", surf or "rock"):
            self.bumps_played += 1

    # ----------------------------------------------------------------- per frame
    def update(self, dt: float, sim_t: float, tel, *, servo_power: bool = True,
               pan_of: Optional[Callable[[Tuple[float, float, float]], float]] = None) -> None:
        """Once per frame: flush merged footsteps, drive the servo loop and the mixer."""
        try:
            if self._pending and (sim_t - self._pending[0][0] >= MERGE_S or len(self._pending) >= 3):
                group = [p for p in self._pending if p[0] - self._pending[0][0] < MERGE_S]
                self._pending = [p for p in self._pending if p[0] - self._pending[0][0] >= MERGE_S]
                self._play_group(group, pan_of)
            if len(self._pending) > 12:
                self._pending = self._pending[-6:]
            cur = float(getattr(tel, "servo_current_a", 0.0)) if tel is not None else 0.0
            state = getattr(tel, "state", "OFF") if tel is not None else "OFF"
            moving = (self._speed > 0.008) or state in ("STAND_UP", "SIT_DOWN")
            if not servo_power or state == "OFF":
                cur, moving = 0.0, False
            self._call("servos", cur, moving)
            self._call("update", dt)
        except Exception as e:                  # pragma: no cover
            log.debug("sound update failed: %s", e)

    def _play_group(self, group, pan_of) -> None:
        if not group:
            return
        base = 0.42 + 0.58 * min(1.0, self._speed / 0.07)
        group = group[:3]
        for k, (t, x, y, z) in enumerate(group):
            try:
                surf = self.surface_at(x, y) or "grass"
            except Exception:
                surf = "grass"
            pan = 0.0
            if pan_of is not None:
                try:
                    pan = float(pan_of((x, y, z)))
                except Exception:
                    pan = 0.0
            if self._call("footstep", surf, strength=base * LAYER_GAINS[min(k, 2)], pan=pan):
                self.steps_played += 1
                self.surfaces_played[surf] = self.surfaces_played.get(surf, 0) + 1

    # ----------------------------------------------------------------- events
    def event(self, name: str) -> None:
        self._call("event", name)

    def ui(self, name: str) -> None:
        self._call("ui", name)

    def ir(self, detected: bool) -> bool:
        """IR rising edge -> soft blip. Returns True on a rising edge."""
        rise = detected and not self._ir_prev
        self._ir_prev = detected
        if rise:
            self._call("event", "ir_detect")
        return rise

    def collapse(self, surface: str = "rock") -> None:
        self._call("bump", surface, 1.0, 0.0)

    def pause(self) -> None:
        self._call("pause_all")
        self._call("stop_servos")

    def resume(self) -> None:
        self._call("resume_all")

    def close(self) -> None:
        try:
            if self.audio is not None:
                self.audio.stop_servos()
                if self.own:
                    self.audio.close()
        except Exception:
            pass
        self.audio = None

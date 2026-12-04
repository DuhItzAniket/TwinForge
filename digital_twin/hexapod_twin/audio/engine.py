"""AudioEngine: the pygame.mixer side of TwinForge sound.

Design goals (SPEC_V2 section 9.3):

* **Never raises into the app.** If there is no audio device, the mixer fails,
  or ``settings.sound`` is False, every method is a silent no-op with the same
  API. Unknown sound/surface/ambient names log once and fall back.
* **One mixer, many handles.** Every ``AudioEngine(...)`` shares one
  process-wide backend (the menu and the simulator may each create one). The
  backend shuts down when the last handle is closed.
* Mixer: 44.1 kHz stereo, 512-sample buffer (about 12 ms), 32 channels;
  channels 0-1 are reserved for the ambience crossfade, 2-4 for the 3 servo
  loop layers. Per-category volumes (master/sfx/ambient), equal-power-ish
  pan via ``Channel.set_volume(left, right)``, voice limits and cooldowns.
* Live settings: ``update()`` re-reads ``settings.sound`` / ``master_volume`` /
  ``sfx_volume`` / ``ambient_volume`` (getattr or dict, with defaults), so a
  settings screen only has to change the fields.
"""
from __future__ import annotations

import functools
import logging
import math
import os
import queue
import random
import threading
import time
from collections import deque

from . import bank, catalog
from .catalog import (AMBIENTS, EVENTS, SURFACES, UI_SOUNDS, resolve_ambient, resolve_event,
                      resolve_surface, resolve_ui)

log = logging.getLogger("hexapod_twin.audio")

MIXER_FREQ = 44100
MIXER_BUFFER = 512
NUM_CHANNELS = 32
AMB_CHANNELS = (0, 1)
SERVO_CHANNELS = (2, 3, 4)
N_RESERVED = 5

AMB_CROSSFADE_S = 2.0
SERVO_GAIN = 0.55          # the servo loop sits well under the footsteps
STEP_LAYER_WINDOW_S = 0.12  # at most STEP_MAX_LAYERS touchdowns in this window (one tripod)
STEP_MAX_LAYERS = 3
STEP_MIN_GAP_S = 0.012     # closer than this = the same touchdown, layered quieter
STEP_BUCKET = 6.0          # token bucket: burst capacity ...
STEP_RATE = 9.0            # ... and sustained footsteps per second

DEFAULTS = {"sound": True, "master_volume": 0.8, "sfx_volume": 1.0, "ambient_volume": 0.6}


def _setting(settings, name):
    d = DEFAULTS[name]
    if settings is None:
        return d
    try:
        v = settings.get(name, d) if isinstance(settings, dict) else getattr(settings, name, d)
    except Exception:
        return d
    if name == "sound":
        return bool(v)
    try:
        return min(1.0, max(0.0, float(v)))
    except (TypeError, ValueError):
        return d


def pan_gains(pan: float) -> tuple[float, float]:
    """-1 (left) .. +1 (right) -> (left, right) gains; centre = (1, 1), constant power at the sides."""
    p = min(1.0, max(-1.0, float(pan)))
    th = (p + 1.0) * math.pi / 4.0
    return min(1.0, math.sqrt(2) * math.cos(th)), min(1.0, math.sqrt(2) * math.sin(th))


def pre_init():
    """Optional: call BEFORE ``pygame.init()`` for low-latency mixer settings."""
    try:
        import pygame
        pygame.mixer.pre_init(MIXER_FREQ, -16, 2, MIXER_BUFFER)
    except Exception:
        pass


def _safe(default=None):
    """Decorator: log the first failure of a public method, never raise."""
    def deco(fn):
        @functools.wraps(fn)
        def wrapper(self, *a, **kw):
            try:
                return fn(self, *a, **kw)
            except Exception as e:                     # pragma: no cover - defensive
                tag = f"{fn.__name__}:{type(e).__name__}"
                if tag not in self._errors:
                    self._errors.add(tag)
                    log.warning("audio: %s failed: %r (further errors of this kind are silent)",
                                fn.__name__, e)
                return default
        return wrapper
    return deco


# ==========================================================================
class _Backend:
    """Process-wide mixer state shared by all AudioEngine handles."""

    def __init__(self, sounds_dir=None):
        self.ok = False
        self.status = "not started"
        self.sounds_dir = sounds_dir
        self._errors: set[str] = set()
        self._lock = threading.RLock()
        self._sounds: dict = {}            # key -> pygame.mixer.Sound (or None if failed)
        self._jobs: queue.Queue = queue.Queue()
        self._worker = None
        self._we_inited = False
        self.refs = 0
        self.paused = False
        self.vol = {"master": DEFAULTS["master_volume"], "sfx": DEFAULTS["sfx_volume"],
                    "ambient": DEFAULTS["ambient_volume"]}
        self.muted = False                 # all handles have sound disabled
        self._voices = {c: deque() for c in catalog.VOICE_LIMITS}
        self._last_play: dict[str, float] = {}
        self._last_variant: dict[str, deque] = {}
        self._step_times: deque = deque()
        self._step_tokens = STEP_BUCKET
        self._step_t = time.perf_counter()
        # ambience crossfade slots: {"id", "fade", "target"}
        self._amb_slots = [None, None]
        self.amb_id = None                 # requested ambience
        self._amb_pending = None
        self._last_pump = time.perf_counter()
        self._last_update_call = 0.0
        # servo loop
        self._servo_level = [0.0, 0.0, 0.0]
        self._servo_on = False
        self._servo_quiet_since = None
        self._servo_t = time.perf_counter()
        self.stats = {"played": 0, "dropped_rate": 0, "dropped_cooldown": 0, "stolen": 0}

    # ---------------------------------------------------------------- start/stop
    def start(self) -> bool:
        import pygame
        init = pygame.mixer.get_init()
        if init is None:
            pygame.mixer.init(MIXER_FREQ, -16, 2, MIXER_BUFFER)
            self._we_inited = True
        elif init[2] < 2 or init[0] not in (44100, 48000):
            pygame.mixer.quit()
            pygame.mixer.init(MIXER_FREQ, -16, 2, MIXER_BUFFER)
            self._we_inited = True
        init = pygame.mixer.get_init()
        if init is None:
            raise RuntimeError("pygame.mixer did not initialise")
        if pygame.mixer.get_num_channels() < NUM_CHANNELS:
            pygame.mixer.set_num_channels(NUM_CHANNELS)
        pygame.mixer.set_reserved(N_RESERVED)
        self._pg = pygame
        drv = os.environ.get("SDL_AUDIODRIVER", "")
        self.status = f"mixer {init[0]} Hz, {init[2]} ch{', driver ' + drv if drv else ''}"
        self.ok = True
        # UI + events are needed at once (menu); everything else loads in the background
        for k in [f"ui:{n}" for n in UI_SOUNDS] + [f"event:{n}" for n in EVENTS]:
            self._load(k)
        rest = [k for k in catalog.all_keys() if catalog.category(k) in ("step", "bump", "servo")]
        for k in rest:
            self._jobs.put(("load", k))
        self._worker = threading.Thread(target=self._work, name="audio-loader", daemon=True)
        self._worker.start()
        return True

    def shutdown(self):
        self._jobs.put(("stop", None))
        if self._worker is not None:
            self._worker.join(timeout=2.0)
        if not self.ok:
            return
        self.ok = False
        try:
            self._pg.mixer.stop()
        except Exception:
            pass
        if self._we_inited:
            try:
                self._pg.mixer.quit()
            except Exception:
                pass
        self._sounds.clear()

    # ---------------------------------------------------------------- loading
    def _work(self):
        while True:
            job, key = self._jobs.get()
            if job == "stop":
                return
            try:
                if job == "load":
                    self._load(key)
            except Exception as e:                     # pragma: no cover
                log.warning("audio: background load of %s failed: %r", key, e)

    def _load(self, key):
        with self._lock:
            if key in self._sounds:
                return self._sounds[key]
        snd = None
        try:
            path = bank.ensure(key, self.sounds_dir)
            snd = self._pg.mixer.Sound(str(path))
        except Exception as e:
            log.warning("audio: cannot load %s: %r", key, e)
        with self._lock:
            self._sounds.setdefault(key, snd)
            return self._sounds[key]

    def sound(self, key):
        with self._lock:
            if key in self._sounds:
                return self._sounds[key]
        return self._load(key)                         # synchronous fallback (small file)

    # ---------------------------------------------------------------- playback
    def _cleanup(self, cat):
        dq = self._voices[cat]
        while dq and (not dq[0][0].get_busy() or dq[0][0].get_sound() is not dq[0][1]):
            dq.popleft()
        if len(dq) > 1:   # drop finished voices in the middle too
            alive = [v for v in dq if v[0].get_busy() and v[0].get_sound() is v[1]]
            dq.clear()
            dq.extend(alive)

    def _play(self, key, cat, gain, pan=0.0):
        if not self.ok or self.muted:
            return False
        snd = self.sound(key)
        if snd is None:
            return False
        g = gain * self.vol["master"] * self.vol["sfx"]
        if g <= 0.001:
            return False
        self._cleanup(cat)
        dq = self._voices[cat]
        limit = catalog.VOICE_LIMITS.get(cat, 4)
        while len(dq) >= limit:
            ch, _s, _t = dq.popleft()
            ch.fadeout(25)
            self.stats["stolen"] += 1
        ch = self._pg.mixer.find_channel(False)
        if ch is None:                                  # all busy: steal the oldest one-shot voice
            oldest = None
            for c, d in self._voices.items():
                if d and (oldest is None or d[0][2] < oldest[1][0][2]):
                    oldest = (c, d)
            if oldest is None:
                return False
            ch = oldest[1].popleft()[0]
            ch.stop()
            self.stats["stolen"] += 1
        l, r = pan_gains(pan)
        ch.set_volume(g * l, g * r)                     # before play: an idle channel keeps it
        ch.play(snd)
        ch.set_volume(g * l, g * r)
        dq.append((ch, snd, time.perf_counter()))
        self.stats["played"] += 1
        return True

    def _cooldown_ok(self, key, now):
        cd = catalog.cooldown(key)
        last = self._last_play.get(key, -1e9)
        if now - last < cd:
            self.stats["dropped_cooldown"] += 1
            return False
        self._last_play[key] = now
        return True

    def _pick_variant(self, base, count):
        recent = self._last_variant.setdefault(base, deque(maxlen=max(1, min(2, count - 2))))
        choices = [v for v in range(1, count + 1) if v not in recent] or list(range(1, count + 1))
        v = random.choice(choices)
        recent.append(v)
        return v

    def ui(self, name):
        n = resolve_ui(name)
        key = f"ui:{n}"
        now = time.perf_counter()
        if not self._cooldown_ok(key, now):
            return False
        return self._play(key, "ui", 1.0)

    def event(self, name):
        n = resolve_event(name)
        key = f"event:{n}"
        now = time.perf_counter()
        if not self._cooldown_ok(key, now):
            return False
        return self._play(key, "event", 1.0)

    def footstep(self, surface, strength=1.0, pan=0.0):
        try:
            strength = float(strength)
        except (TypeError, ValueError):
            strength = 1.0
        if not (strength > 0.03):
            return False
        strength = min(1.0, strength)
        s = resolve_surface(surface)
        now = time.perf_counter()
        # token bucket (sustained rate) ...
        self._step_tokens = min(STEP_BUCKET, self._step_tokens + (now - self._step_t) * STEP_RATE)
        self._step_t = now
        # ... and at most STEP_MAX_LAYERS touchdowns per tripod window
        while self._step_times and now - self._step_times[0] > STEP_LAYER_WINDOW_S:
            self._step_times.popleft()
        if len(self._step_times) >= STEP_MAX_LAYERS or self._step_tokens < 1.0:
            self.stats["dropped_rate"] += 1
            return False
        layer = sum(1 for t in self._step_times if now - t < STEP_MIN_GAP_S)
        self._step_times.append(now)
        self._step_tokens -= 1.0
        v = self._pick_variant(f"step:{s}", catalog.STEP_VARIANTS)
        gain = (0.35 + 0.65 * strength) * 10 ** (random.uniform(-1.5, 1.5) / 20.0)
        gain *= (1.0, 0.71, 0.56)[min(layer, 2)]        # layered feet of one tripod: quieter
        return self._play(catalog.step_key(s, v), "step", gain, pan)

    def bump(self, surface, strength=1.0, pan=0.0):
        s = resolve_surface(surface, catalog.FALLBACK_BUMP)
        now = time.perf_counter()
        if not self._cooldown_ok(f"bump:{s}", now) or now - self._last_play.get("bump:any", -1) < 0.06:
            return False
        self._last_play["bump:any"] = now
        v = self._pick_variant(f"bump:{s}", catalog.BUMP_VARIANTS)
        try:
            strength = min(1.0, max(0.2, float(strength)))
        except (TypeError, ValueError):
            strength = 1.0
        return self._play(catalog.bump_key(s, v), "bump", strength, pan)

    # ---------------------------------------------------------------- servo loop
    def servos(self, current_a, moving):
        if not self.ok:
            return
        now = time.perf_counter()
        dt = min(0.25, max(0.0, now - self._servo_t))
        self._servo_t = now
        try:
            i = max(0.0, float(current_a))
        except (TypeError, ValueError):
            i = 0.0
        if not math.isfinite(i):
            i = 0.0
        sm = lambda x, a, b: 0.0 if x <= a else 1.0 if x >= b else (lambda t: t * t * (3 - 2 * t))((x - a) / (b - a))
        overall = sm(i, 0.3, 2.5) * (0.55 + 0.45 * sm(i, 2.0, 12.0))
        w_strain = sm(i, 9.0, 15.0)
        w_walk = (1.0 if moving else 0.3) * sm(i, 2.0, 9.0) * (1.0 - 0.5 * w_strain)
        w_idle = max(0.0, 1.0 - w_walk - w_strain) if overall > 0 else 0.0
        targets = [overall * w_idle, overall * w_walk, overall * w_strain]
        for k in range(3):                               # attack 80 ms, release 300 ms
            tc = 0.08 if targets[k] > self._servo_level[k] else 0.30
            a = 1.0 - math.exp(-dt / tc) if dt > 0 else 0.0
            self._servo_level[k] += (targets[k] - self._servo_level[k]) * a
        loud = max(self._servo_level) > 0.01
        if loud and not self._servo_on and not self.muted:
            self._servo_start()
        if self._servo_on:
            g = SERVO_GAIN * self.vol["master"] * self.vol["sfx"] * (0.0 if self.muted else 1.0)
            for k, chn in enumerate(SERVO_CHANNELS):
                lv = self._servo_level[k]
                self._pg.mixer.Channel(chn).set_volume(g * math.sqrt(max(0.0, lv)) * 0.9)
            if not loud:
                if self._servo_quiet_since is None:
                    self._servo_quiet_since = now
                elif now - self._servo_quiet_since > 1.5:
                    self.servo_stop()
            else:
                self._servo_quiet_since = None

    def _servo_start(self):
        for k, (name, chn) in enumerate(zip(catalog.SERVO_LAYERS, SERVO_CHANNELS)):
            snd = self.sound(f"servo:{name}")
            if snd is None:
                return
            ch = self._pg.mixer.Channel(chn)
            ch.set_volume(0.0)
            ch.play(snd, loops=-1)
            ch.set_volume(0.0)
        self._servo_on = True
        self._servo_quiet_since = None

    def servo_stop(self):
        if self.ok and self._servo_on:
            for chn in SERVO_CHANNELS:
                self._pg.mixer.Channel(chn).fadeout(150)
        self._servo_on = False
        self._servo_level = [0.0, 0.0, 0.0]

    # ---------------------------------------------------------------- ambience
    def set_ambient(self, ambient_id):
        aid = resolve_ambient(ambient_id)
        if aid == self.amb_id:
            return
        self.amb_id = aid
        if not self.ok:
            return
        if aid is not None and f"amb:{aid}" not in self._sounds:
            self._amb_pending = aid
            self._jobs.put(("load", f"amb:{aid}"))
        else:
            self._amb_pending = None
            self._amb_switch(aid)

    def _amb_switch(self, aid):
        immediate = time.perf_counter() - self._last_update_call > 1.0   # update() not being called
        for s in self._amb_slots:
            if s is not None:
                s["target"] = 0.0
                if immediate:
                    s["fade"] = 0.0
        if aid is None or self.muted:
            self._amb_apply()
            return
        snd = self._sounds.get(f"amb:{aid}")
        if snd is None:
            self._amb_apply()
            return
        # reuse a slot already playing this ambience (quick A->B->A switches)
        for i, s in enumerate(self._amb_slots):
            if s is not None and s["id"] == aid:
                s["target"] = 1.0
                if immediate:
                    s["fade"] = 1.0
                self._amb_apply()
                return
        i = 0 if self._amb_slots[0] is None or (self._amb_slots[1] is not None and
                                                self._amb_slots[0]["fade"] <= self._amb_slots[1]["fade"]) else 1
        ch = self._pg.mixer.Channel(AMB_CHANNELS[i])
        ch.stop()
        ch.set_volume(0.0)
        ch.play(snd, loops=-1)
        self._amb_slots[i] = {"id": aid, "fade": 1.0 if immediate else 0.0, "target": 1.0}
        self._amb_apply()

    def _amb_apply(self):
        for i, s in enumerate(self._amb_slots):
            if s is None:
                continue
            ch = self._pg.mixer.Channel(AMB_CHANNELS[i])
            if s["fade"] <= 0.0 and s["target"] <= 0.0:
                ch.stop()
                self._amb_slots[i] = None
                continue
            trim = 10 ** (catalog.AMBIENT_TRIM_DB.get(s["id"], 0.0) / 20.0)
            g = self.vol["master"] * self.vol["ambient"] * trim * math.sin(0.5 * math.pi * s["fade"])
            ch.set_volume(0.0 if self.muted else g)

    def pump(self):
        """Advance crossfades and deferred work (called from update() and every API call)."""
        if not self.ok:
            return
        now = time.perf_counter()
        dt = min(0.25, max(0.0, now - self._last_pump))
        self._last_pump = now
        if self._amb_pending is not None and f"amb:{self._amb_pending}" in self._sounds:
            aid, self._amb_pending = self._amb_pending, None
            if aid == self.amb_id:
                self._amb_switch(aid)
        step = dt / AMB_CROSSFADE_S
        changed = False
        for s in self._amb_slots:
            if s is not None and s["fade"] != s["target"]:
                d = s["target"] - s["fade"]
                s["fade"] += max(-step, min(step, d))
                changed = True
        if changed:
            self._amb_apply()

    def set_volumes(self, master=None, sfx=None, ambient=None):
        for k, v in (("master", master), ("sfx", sfx), ("ambient", ambient)):
            if v is not None:
                try:
                    self.vol[k] = min(1.0, max(0.0, float(v)))
                except (TypeError, ValueError):
                    pass
        if self.ok:
            self._amb_apply()

    def set_muted(self, muted):
        muted = bool(muted)
        if muted == self.muted:
            return
        self.muted = muted
        if not self.ok:
            return
        if muted:
            self.servo_stop()
            for d in self._voices.values():
                for ch, _s, _t in d:
                    ch.fadeout(80)
                d.clear()
            self._amb_apply()
        else:
            aid, self.amb_id = self.amb_id, "__none__"
            for i, s in enumerate(self._amb_slots):
                if s is not None:
                    self._pg.mixer.Channel(AMB_CHANNELS[i]).stop()
            self._amb_slots = [None, None]
            self.set_ambient(aid)

    def pause_all(self):
        if self.ok and not self.paused:
            self._pg.mixer.pause()
            self.paused = True

    def resume_all(self):
        if self.ok and self.paused:
            self._pg.mixer.unpause()
            self.paused = False


_BACKEND: _Backend | None = None
_BACKEND_LOCK = threading.Lock()
_BACKEND_FAILED_AT = 0.0


def _acquire_backend(sounds_dir=None):
    """Shared backend (refcounted) or None if audio is unavailable."""
    global _BACKEND, _BACKEND_FAILED_AT
    with _BACKEND_LOCK:
        if _BACKEND is not None and _BACKEND.ok:
            _BACKEND.refs += 1
            return _BACKEND
        if time.perf_counter() - _BACKEND_FAILED_AT < 5.0 and _BACKEND_FAILED_AT:
            return None
        b = _Backend(sounds_dir)
        try:
            b.start()
        except Exception as e:
            _BACKEND_FAILED_AT = time.perf_counter()
            log.warning("audio: disabled (no usable audio device / mixer): %r", e)
            try:
                b.shutdown()
            except Exception:
                pass
            return None
        b.refs = 1
        _BACKEND = b
        return b


def _release_backend(b):
    global _BACKEND
    with _BACKEND_LOCK:
        if b is None:
            return
        b.refs -= 1
        if b.refs <= 0:
            try:
                b.shutdown()
            finally:
                if _BACKEND is b:
                    _BACKEND = None


# ==========================================================================
class AudioEngine:
    """Sound for menu and simulator. Safe to construct anywhere; never raises.

    ``AudioEngine(settings)`` after ``pygame.init()``. Without an audio device,
    or with ``settings.sound == False``, it behaves as a silent no-op (and
    starts the mixer later if sound is switched on in the settings).
    """

    SURFACES = SURFACES
    AMBIENTS = AMBIENTS
    UI_SOUNDS = UI_SOUNDS
    EVENTS = EVENTS

    def __init__(self, settings=None, *, sounds_dir=None, enabled=None):
        self._errors: set[str] = set()
        self.settings = settings
        self._sounds_dir = sounds_dir
        self._b: _Backend | None = None
        self._closed = False
        self._forced = enabled
        self._seen = None
        self._next_sync = 0.0
        self._amb_want = None
        self._uses_servo = False
        self._sync_settings(force=True)

    # ---------------------------------------------------------------- state
    @property
    def available(self) -> bool:
        """True when sound is actually reaching a mixer."""
        return self._b is not None and self._b.ok and not self._b.muted

    @property
    def enabled(self) -> bool:
        return self._want_sound()

    @property
    def status(self) -> str:
        if self._closed:
            return "closed"
        if not self._want_sound():
            return "sound off (settings)"
        if self._b is None or not self._b.ok:
            return "no audio device (silent)"
        return self._b.status

    @property
    def stats(self) -> dict:
        return dict(self._b.stats) if self._b else {}

    def _want_sound(self):
        if self._forced is not None:
            return bool(self._forced)
        return _setting(self.settings, "sound")

    def _attach(self):
        if self._b is None and not self._closed:
            self._b = _acquire_backend(self._sounds_dir)
            if self._b is not None:
                self._b.set_muted(False)
                if self._amb_want is not None:
                    self._b.set_ambient(self._amb_want)

    def _sync_settings(self, force=False):
        now = time.perf_counter()
        if not force and now < self._next_sync:
            return
        self._next_sync = now + 0.25
        cur = (self._want_sound(), _setting(self.settings, "master_volume"),
               _setting(self.settings, "sfx_volume"), _setting(self.settings, "ambient_volume"))
        if cur == self._seen:
            return
        prev, self._seen = self._seen, cur
        want, m, s, a = cur
        if want:
            self._attach()
        if self._b is not None:
            if prev is None or prev[1:] != cur[1:]:
                self._b.set_volumes(m, s, a)
            self._b.set_muted(not want)

    def _ready(self):
        if self._closed:
            return None
        self._sync_settings()
        b = self._b
        if b is None or not b.ok:
            return None
        b.pump()
        return None if b.muted else b

    # ---------------------------------------------------------------- API
    @_safe(False)
    def ui(self, name) -> bool:
        """UI sound: move, select, back, toggle_on, toggle_off, error, start, screenshot,
        record_start, record_stop, slider."""
        b = self._ready()
        return b.ui(name) if b else (resolve_ui(name) and False)

    @_safe(False)
    def event(self, name) -> bool:
        """Robot event: arm, disarm, mode_auto, mode_manual, ir_detect, estop, pid_off, pid_on,
        warning, failure, chirp."""
        b = self._ready()
        return b.event(name) if b else (resolve_event(name) and False)

    @_safe(False)
    def footstep(self, surface, strength=1.0, pan=0.0) -> bool:
        """Foot touchdown on ``surface`` (SURFACES or an alias). Rate-limited; returns True if played."""
        b = self._ready()
        return b.footstep(surface, strength, pan) if b else (resolve_surface(surface) and False)

    @_safe(False)
    def bump(self, surface, strength=1.0, pan=0.0) -> bool:
        """Robot hits an obstacle made of ``surface`` (default 'rock' for unknown names)."""
        b = self._ready()
        return b.bump(surface, strength, pan) if b else False

    @_safe(None)
    def servos(self, current_a, moving) -> None:
        """Call every frame: servo whine/buzz loop modulated by total servo current (A)."""
        b = self._ready()
        if b:
            self._uses_servo = True
            b.servos(current_a, bool(moving))

    @_safe(None)
    def set_ambient(self, ambient_id) -> None:
        """Crossfade to a looping ambience (AMBIENTS, a world id, or None/'none' for silence)."""
        self._amb_want = ambient_id
        self._sync_settings()
        if self._b is not None and self._b.ok:
            self._b.set_ambient(ambient_id)
        else:
            resolve_ambient(ambient_id)

    @property
    def ambient(self):
        return resolve_ambient(self._amb_want) if self._amb_want is not None else None

    @_safe(None)
    def set_volumes(self, master=None, sfx=None, ambient=None) -> None:
        """Override category volumes (0..1). Settings changes later take over again."""
        if self._b is not None:
            self._b.set_volumes(master, sfx, ambient)

    @_safe(None)
    def set_enabled(self, on: bool) -> None:
        self._forced = bool(on)
        self._sync_settings(force=True)

    @_safe(None)
    def pause_all(self) -> None:
        if self._b is not None:
            self._b.pause_all()

    @_safe(None)
    def resume_all(self) -> None:
        if self._b is not None:
            self._b.resume_all()

    @_safe(None)
    def stop_servos(self) -> None:
        if self._b is not None and self._b.ok:
            self._b.servo_stop()

    @_safe(None)
    def update(self, dt: float = 0.0) -> None:
        """Once per frame: settings sync, ambience crossfade, background loads."""
        if self._closed:
            return
        self._sync_settings()
        if self._b is not None and self._b.ok:
            self._b._last_update_call = time.perf_counter()
            self._b.pump()

    @_safe(None)
    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        b, self._b = self._b, None
        if b is not None:
            if self._uses_servo and b.ok:
                b.servo_stop()
            _release_backend(b)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def __repr__(self):
        return f"<AudioEngine {self.status}>"


class NullAudioEngine(AudioEngine):
    """Explicitly silent engine with the same API (never touches pygame.mixer)."""

    def __init__(self, settings=None, **_kw):
        super().__init__(settings, enabled=False)

    def _attach(self):
        return None

    @property
    def status(self) -> str:
        return "silent (NullAudioEngine)"


_SHARED: AudioEngine | None = None


def get_audio(settings=None) -> AudioEngine:
    """A process-wide shared AudioEngine handle (created on first use)."""
    global _SHARED
    if _SHARED is None or _SHARED._closed:
        _SHARED = AudioEngine(settings)
    elif settings is not None:
        _SHARED.settings = settings
    return _SHARED

"""Scripted runs of the Studio for --smoke and --screenshot (self-closing).

A tour is a list of steps executed from Tk ``after()`` callbacks:
``("do", fn)``, ``("wait", condition, settle_s, timeout_s)``, ``("shot", filename)``,
``("sleep", seconds)``. The window closes itself at the end.
"""
from __future__ import annotations

import time
from pathlib import Path
from typing import Callable, List

from .schema import ALL_FIELDS


class Tour:
    def __init__(self, app, steps: List[tuple], on_done: Callable[[], None]):
        self.app = app
        self.steps = list(steps)
        self.on_done = on_done
        self.failed: List[str] = []

    def start(self, delay_ms: int = 1200):
        self.app.after(delay_ms, self._next)

    def _next(self):
        if self.app._closing:
            return
        if not self.steps:
            self.on_done()
            return
        st = self.steps.pop(0)
        kind = st[0]
        try:
            if kind == "do":
                st[1]()
                self.app.after(150, self._next)
            elif kind == "sleep":
                self.app.after(int(st[1] * 1000), self._next)
            elif kind == "shot":
                self.app.lift()
                self.app.attributes("-topmost", True)
                self.app.update()

                def grab():
                    try:
                        self.app.screenshot(st[1])
                    except Exception as e:
                        self.failed.append(f"screenshot {st[1]}: {e}")
                        print("[tour] screenshot failed:", e, flush=True)
                    self.app.attributes("-topmost", False)
                    self.app.after(150, self._next)
                self.app.after(700, grab)
            elif kind == "wait":
                cond, settle = st[1], st[2]
                timeout = st[3] if len(st) > 3 else 120.0
                t0 = time.perf_counter()

                def poll():
                    if self.app._closing:
                        return
                    ok = False
                    try:
                        ok = bool(cond())
                    except Exception:
                        ok = False
                    if ok:
                        self.app.after(int(settle * 1000), self._next)
                    elif time.perf_counter() - t0 > timeout:
                        self.failed.append(f"timeout waiting ({timeout:.0f} s)")
                        print("[tour] wait timed out", flush=True)
                        self.app.after(10, self._next)
                    else:
                        self.app.after(200, poll)
                poll()
            else:
                raise ValueError(kind)
        except Exception as e:
            self.failed.append(f"{kind}: {e}")
            print(f"[tour] step {kind} failed: {e}", flush=True)
            self.app.after(10, self._next)


def _select_preset(app, name):
    app.preset_var.set(name)
    app.on_preset(name)


def _set_choice(app, path, value):
    spec, w = app.entries[path]
    w.set(str(value))
    app._on_choice(spec, str(value))


def _cal_done(app):
    return (not app.cal_runner.busy) and app.cal is not None and app._refresh_after is None


def _hw_idle(app):
    t = app.hw_tab
    return app._refresh_after is None and (t is None or t._after is None)


def _hw_preset(app, key):
    from ..hardware import PRESETS as HP
    app.hw_tab._on_preset(HP[key]["label"])


def _systems(app, on: bool):
    sw = app.sys_switches["systems"]
    (sw.select if on else sw.deselect)()
    app.on_systems_switch("systems")


def _hardware_check(app):
    """Smoke: the Hardware & Sensors view, an actuator profile and the systems switch reach the config."""
    from ..systems import actuator_db
    cfg = app.cfg
    hw = dict(cfg.hardware or {})
    prof = actuator_db.get_profile("ds3218")
    res = dict(
        tab_built=app.hw_tab is not None and app.hw_tab.report is not None,
        sensors=len(cfg.sensors or []),
        coprocessor=hw.get("coprocessor"),
        actuator=hw.get("actuator"),
        servo_model=cfg.servo.model,
        torque_6v_ok=abs(cfg.servo.stall_torque_kgcm_6v - prof.stall_torque_kgcm_at(6.0)) < 1e-9,
        systems=bool(hw.get("systems")),
        hw_card=[c.value for c in app._hw_checks()],
        hw_verdict=getattr(app.hw_rep, "verdict", None),
    )
    res["ok"] = bool(res["tab_built"] and res["sensors"] >= 10 and res["coprocessor"] == "rpi4"
                     and res["actuator"] == "ds3218" and res["torque_6v_ok"] and res["systems"]
                     and app.hw_rep is not None)
    app.smoke_log["hardware"] = res


def screenshot_tour(app, out_dir: Path) -> List[tuple]:
    out_dir = Path(out_dir)
    s = [
        ("sleep", 1.0),
        ("do", lambda: app.tabs.set("Morphology")),
        ("do", app.on_calibrate),
        ("wait", lambda: _cal_done(app), 0.8, 90),
        ("do", lambda: app._help(ALL_FIELDS["femur_mm"])),
        ("shot", out_dir / "studio_main.png"),
        # Power tab: catalogue parts + systems model
        ("do", lambda: app.tabs.set("Power")),
        ("do", lambda: _systems(app, True)),
        ("wait", lambda: _hw_idle(app), 0.6, 20),
        ("shot", out_dir / "studio_systems.png"),
        # Hardware & Sensors: the Mk2 virtual prototype, recommended build
        ("do", lambda: _select_preset(app, "Hexapod Mk2 (virtual prototype)")),
        ("do", lambda: app.show_view("hardware")),
        ("do", lambda: _hw_preset(app, "mk2_recommended")),
        ("wait", lambda: _hw_idle(app), 0.8, 20),
        ("shot", out_dir / "studio_hardware_tab.png"),
        # the same suite bolted onto the as-built electronics: the validator's report view
        ("do", lambda: _hw_preset(app, "mk2_on_mega")),
        ("do", lambda: app.hw_tab.set_view("report")),
        ("wait", lambda: _hw_idle(app), 0.8, 20),
        ("shot", out_dir / "hardware_validation.png"),
        ("do", lambda: app.hw_tab.set_view("editor")),
        ("do", lambda: app.show_view("config")),
        # 8 legs
        ("do", lambda: _select_preset(app, "Octopod")),
        ("do", app.on_calibrate),
        ("wait", lambda: _cal_done(app), 0.8, 90),
        ("do", lambda: app._help(ALL_FIELDS["num_legs"])),
        ("shot", out_dir / "studio_octopod.png"),
        # 4 legs x 2 DOF (warnings)
        ("do", lambda: _select_preset(app, "Quadruped")),
        ("do", lambda: _set_choice(app, "dof_per_leg", 2)),
        ("sleep", 0.6),
        ("do", app.on_calibrate),
        ("wait", lambda: _cal_done(app), 0.8, 90),
        ("do", lambda: app._help(ALL_FIELDS["dof_per_leg"])),
        ("shot", out_dir / "studio_quad_2dof_warnings.png"),
        # auto-tune on the real robot
        ("do", lambda: _select_preset(app, "Hexapod H1 (as built)")),
        ("do", lambda: app.tabs.set("Control")),
        ("do", app.on_calibrate),
        ("wait", lambda: _cal_done(app), 0.5, 90),
        ("do", app.on_autotune),
        ("wait", lambda: "autotune" in app.smoke_log and (app.tune is None or app._cal_state_now() == "done"), 1.0, 240),
        ("do", lambda: app._help(ALL_FIELDS["pid_heading.kp"])),
        ("shot", out_dir / "studio_autotune.png"),
    ]
    return s


def smoke_tour(app, shot_path=None, launch: bool = False, autotune: bool = False,
               lab: bool = False) -> List[tuple]:
    s = [
        ("sleep", 0.8),
        ("do", app.on_calibrate),
        ("wait", lambda: _cal_done(app), 0.5, 90),
    ]
    if shot_path:
        s.append(("shot", Path(shot_path)))
    s += [
        ("do", app.on_export_fw),
        ("wait", lambda: not app.compile_runner.busy, 0.3, 240),
        ("do", app.on_export_mjcf),
    ]
    if launch:
        s += [
            ("do", app.on_launch),
            ("wait", lambda: all(p.poll() is not None for p in app.launched), 0.5, 180),
            ("do", lambda: app._check_launch(app.launched[-1]) if app.launched else None),
        ]
    # Hardware & Sensors view, actuator profile, systems model
    s += [
        ("do", lambda: app.show_view("hardware")),
        ("do", lambda: _hw_preset(app, "mk2_recommended")),
        ("wait", lambda: _hw_idle(app), 0.3, 20),
        ("do", lambda: app.on_actuator("ds3218")),
        ("do", lambda: app.show_view("config")),
        ("do", lambda: _systems(app, True)),
        ("wait", lambda: _hw_idle(app), 0.3, 20),
        ("do", lambda: _hardware_check(app)),
    ]
    if lab:
        s += [
            ("do", app.on_sensor_lab),
            ("wait", lambda: all(p.poll() is not None for p in app.launched), 0.5, 240),
            ("do", lambda: app._check_launch(app.launched[-1]) if app.launched else None),
        ]
    if autotune:
        s += [
            ("do", app.on_autotune),
            ("wait", lambda: "autotune" in app.smoke_log, 0.5, 240),
        ]
    # edit a field through the form and check validation + debounce
    s += [
        ("do", lambda: _type(app, "femur_mm", "abc")),
        ("do", lambda: app.smoke_log.__setitem__("validation_rejects_text", "femur_mm" in app.invalid)),
        ("do", lambda: _type(app, "femur_mm", "95")),
        ("wait", lambda: app._refresh_after is None, 0.2, 10),
        ("do", lambda: app.smoke_log.__setitem__("edit_applied", abs(app.cfg.femur_mm - 95.0) < 1e-9
                                                 and app.preset_var.get() == "Custom")),
    ]
    return s


def _type(app, path, text):
    spec, w = app.entries[path]
    w.delete(0, "end")
    w.insert(0, text)
    app._on_entry(spec)

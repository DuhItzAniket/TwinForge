"""Controller doctor: why is (or isn't) the gamepad working? Windows diagnostics.

``diagnose_controllers()`` returns a structured status plus friendly hints. It
combines four quick sources (about 1.2 s in total on the development laptop, budget < 3 s):

1. **Registry + cfgmgr32** (native, a few ms): every USB/HID device instance
   Windows has ever seen under ``HKLM\\SYSTEM\\CurrentControlSet\\Enum``, with
   ``CM_Locate_DevNode`` / ``CM_Get_DevNode_Status`` for presence and problem
   code. This finds the ghost entries of previously connected
   "Xbox 360 Controller for Windows" pads and the Code-43 dongle.
2. **PowerShell CIM** (``Get-CimInstance Win32_PnPEntity``, about 1.1 s):
   cross-check of present devices with their localised names and error codes.
   Skipped silently if PowerShell is missing or slow (hard timeout).
3. **XInput** slots 0-3 (thread-safe).
4. **SDL** devices, if the caller passes them (``gm.sdl_devices()``); SDL is not
   touched here, so this function is safe to run in a worker thread.

The Code-43 case seen during development: the RedGear 2.4 GHz dongle shows as
"Unknown USB Device (Device Descriptor Request Failed)", USB\\VID_0000&PID_0002,
problem 43 (CM_PROB_FAILED_POST_START), on the same port where the
Xbox 360 Controller (VID_045E PID_028E) was seen before. That is a USB-level
failure (power/port/dongle), not an app problem.

Run ``python -m hexapod_twin.input.doctor`` for a text report.
"""
from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import threading
import time
from concurrent.futures import Future
from typing import Any, Callable, Dict, List, Optional

# Microsoft Xbox controller product ids (USB VID_045E)
XBOX_PIDS = {
    "028E": "Xbox 360 Controller (wired / compatible dongle)",
    "028F": "Xbox 360 Wireless Controller",
    "0291": "Xbox 360 Wireless Receiver",
    "0719": "Xbox 360 Wireless Receiver for Windows",
    "02D1": "Xbox One Controller", "02DD": "Xbox One Controller", "02E3": "Xbox Elite Controller",
    "02EA": "Xbox One S Controller", "02FD": "Xbox One S Controller (BT)", "0B00": "Xbox Elite 2",
    "0B12": "Xbox Series Controller", "0B13": "Xbox Series Controller (BT)", "02FE": "Xbox Wireless Adapter",
}
XINPUT_SERVICES = {"xusb22", "xboxgip", "dc1-controller", "xinputhid"}
USB_FAILURE_NAMES = {
    "0001": "Unknown USB Device (Device Failed Enumeration)",
    "0002": "Unknown USB Device (Device Descriptor Request Failed)",
    "0003": "Unknown USB Device (Set Address Failed)",
    "0004": "Unknown USB Device (Configuration Descriptor Request Failed)",
    "0005": "Unknown USB Device (Port Reset Failed)",
    "0006": "Unknown USB Device (Invalid Configuration Descriptor)",
    "0007": "Unknown USB Device (Link in Compliance Mode)",
    "0008": "Unknown USB Device (Port Reset Failed)",
}
PROBLEM_TEXT = {
    10: "device cannot start (Code 10)",
    28: "drivers are not installed (Code 28)",
    43: "Windows stopped the device because it reported problems (Code 43)",
    45: "device is not connected (Code 45)",
}
CM_PROB_FAILED_POST_START = 43
DN_HAS_PROBLEM = 0x00000400

_VIDPID = re.compile(r"VID_([0-9A-F]{4})&PID_([0-9A-F]{4})", re.I)


# ----------------------------------------------------------------------------
# low level Windows helpers (all fail soft)
# ----------------------------------------------------------------------------
def _clean_desc(v: Any) -> str:
    """'@usb.inf,%usb\\device_descriptor_failure.devicedesc%;Unknown USB ...' -> 'Unknown USB ...'."""
    if not isinstance(v, str):
        return ""
    return v.split(";", 1)[1] if v.startswith("@") and ";" in v else v


def _registry_devices(errors: List[str]) -> List[Dict[str, Any]]:
    """USB/HID device instances recorded in the registry that look relevant."""
    try:
        import winreg
    except ImportError:
        return []
    out: List[Dict[str, Any]] = []
    root = r"SYSTEM\CurrentControlSet\Enum"
    for bus in ("USB", "HID"):
        try:
            kb = winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, root + "\\" + bus)
        except OSError as e:
            errors.append(f"registry {bus}: {e}")
            continue
        i = 0
        while True:
            try:
                hwid = winreg.EnumKey(kb, i)
            except OSError:
                break
            i += 1
            try:
                kh = winreg.OpenKey(kb, hwid)
            except OSError:
                continue
            j = 0
            while True:
                try:
                    inst = winreg.EnumKey(kh, j)
                except OSError:
                    break
                j += 1
                try:
                    ki = winreg.OpenKey(kh, inst)
                except OSError:
                    continue

                def q(name):
                    try:
                        return winreg.QueryValueEx(ki, name)[0]
                    except OSError:
                        return None
                rec = {"instance_id": f"{bus}\\{hwid}\\{inst}", "hwid": hwid,
                       "name": _clean_desc(q("FriendlyName")) or _clean_desc(q("DeviceDesc")),
                       "desc_raw": q("DeviceDesc") or "", "service": (q("Service") or ""),
                       "location": q("LocationInformation") or "", "bus": bus}
                kind = _classify_kind(rec)
                if kind:
                    rec["kind"] = kind
                    out.append(rec)
    return out


def _classify_kind(rec: Dict[str, Any]) -> Optional[str]:
    """xinput_pad | xinput_receiver | hid_gamepad | xinput_hid_child | usb_failed | None."""
    hwid = rec.get("hwid", "").upper()
    desc = (rec.get("desc_raw") or rec.get("name") or "").lower()
    svc = (rec.get("service") or "").lower()
    bus = rec.get("bus", "USB")
    m = _VIDPID.search(hwid)
    vid, pid = (m.group(1).upper(), m.group(2).upper()) if m else ("", "")
    rec["vid"], rec["pid"] = vid, pid
    if "SYNTHETICGAMEPAD" in rec.get("instance_id", "").upper():
        return None
    if bus == "USB" and vid == "0000":
        return "usb_failed"
    if "&IG_" in hwid:
        return "xinput_hid_child"           # DirectInput view of an XInput pad (not a 2nd pad)
    if bus == "USB" and (svc in XINPUT_SERVICES or (vid == "045E" and pid in XBOX_PIDS)):
        if pid in ("0719", "0291", "02FE") and vid == "045E":
            return "xinput_receiver"
        return "xinput_pad"
    if bus == "HID" and ("hid_device_system_game" in desc or "game controller" in desc or "gamepad" in desc
                         or "joystick" in desc):
        return "hid_gamepad"
    return None


class _CfgMgr:
    """cfgmgr32 presence/status lookup."""

    def __init__(self) -> None:
        self.ok = False
        try:
            import ctypes
            from ctypes import wintypes
            self.ct = ctypes
            self.dll = ctypes.WinDLL("cfgmgr32")
            self.loc = self.dll.CM_Locate_DevNodeW
            self.loc.argtypes = [ctypes.POINTER(wintypes.DWORD), ctypes.c_wchar_p, wintypes.ULONG]
            self.loc.restype = wintypes.DWORD
            self.stat = self.dll.CM_Get_DevNode_Status
            self.stat.argtypes = [ctypes.POINTER(wintypes.ULONG), ctypes.POINTER(wintypes.ULONG),
                                  wintypes.DWORD, wintypes.ULONG]
            self.stat.restype = wintypes.DWORD
            self.DW, self.UL = wintypes.DWORD, wintypes.ULONG
            self.ok = True
        except Exception:
            self.ok = False

    def status(self, instance_id: str):
        """-> (present, problem_code or None, status_flags) or None if unknown."""
        if not self.ok:
            return None
        ct = self.ct
        dn = self.DW(0)
        try:
            r = self.loc(ct.byref(dn), instance_id, 0)          # CM_LOCATE_DEVNODE_NORMAL
        except Exception:
            return None
        if r != 0:
            return (False, None, 0)
        st, pb = self.UL(0), self.UL(0)
        try:
            r = self.stat(ct.byref(st), ct.byref(pb), dn.value, 0)
        except Exception:
            return (True, None, 0)
        if r != 0:
            return (True, None, 0)
        prob = int(pb.value) if (st.value & DN_HAS_PROBLEM) else 0
        return (True, prob, int(st.value))


def _powershell_cim(timeout_s: float, errors: List[str]) -> Optional[List[Dict[str, Any]]]:
    """Present PnP devices (game classes, HID, anything with an error) via CIM. None on failure."""
    if timeout_s < 0.3:
        return None
    ps = os.path.join(os.environ.get("SystemRoot", r"C:\Windows"), "System32", "WindowsPowerShell",
                      "v1.0", "powershell.exe")
    if not os.path.exists(ps):
        ps = "powershell.exe"
    script = ("$ErrorActionPreference='SilentlyContinue';"
              "Get-CimInstance -ClassName Win32_PnPEntity -Filter \"PNPClass='XnaComposite' OR "
              "PNPClass='XboxComposite' OR PNPClass='HIDClass' OR ConfigManagerErrorCode<>0\" | "
              "Select-Object Name,PNPClass,DeviceID,ConfigManagerErrorCode,Status,Service | "
              "ConvertTo-Json -Compress")
    flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)       # no console flash in the frozen app
    try:
        cp = subprocess.run([ps, "-NoProfile", "-NonInteractive", "-ExecutionPolicy", "Bypass",
                             "-Command", script], capture_output=True, timeout=timeout_s,
                            creationflags=flags, stdin=subprocess.DEVNULL)
    except subprocess.TimeoutExpired:
        errors.append(f"powershell: timed out after {timeout_s:.1f} s")
        return None
    except (OSError, ValueError) as e:
        errors.append(f"powershell: {e}")
        return None
    txt = cp.stdout.decode("utf-8", "replace").strip()
    if not txt:
        return []
    try:
        data = json.loads(txt)
    except ValueError as e:
        errors.append(f"powershell json: {e}")
        return None
    if isinstance(data, dict):
        data = [data]
    return [d for d in data if isinstance(d, dict)]


def _xinput_scan() -> Dict[str, Any]:
    try:
        from . import xinput
        x = xinput.shared()
        res = xinput.scan()
        res["battery"] = [x.battery(i) if ok else None for i, ok in enumerate(res["slots"])]
        return res
    except Exception as e:   # pragma: no cover
        return {"available": False, "slots": [False] * 4, "error": str(e), "battery": [None] * 4}


def _port_of(rec: Dict[str, Any]) -> str:
    """Instance suffix identifies the physical port for non-serial USB devices."""
    return rec.get("instance_id", "").rsplit("\\", 1)[-1].upper()


def _nice_location(loc: str) -> str:
    m = re.match(r"Port_#(\d+)\.Hub_#(\d+)", loc or "")
    return f"USB port {int(m.group(1))} on hub {int(m.group(2))}" if m else (loc or "unknown port")


# ----------------------------------------------------------------------------
# classification (pure; unit-tested with synthetic records)
# ----------------------------------------------------------------------------
REDGEAR_HINTS = [
    "RedGear pads: turn the controller on with HOME and wait until the LED stops blinking (paired).",
    "Hold HOME for about 5 s to switch between X-input and D-input mode. X-input is recommended "
    "(it shows up as 'Xbox 360 Controller for Windows'); D-input also works with the generic layout.",
]


def classify(devices: List[Dict[str, Any]], xinput: Dict[str, Any],
             sdl: Optional[List[Dict[str, Any]]] = None) -> Dict[str, Any]:
    """Decide status/headline/hints from device records (each: kind, present, problem, name,
    instance_id, location). Pure function, no OS access."""
    present = [d for d in devices if d.get("present")]
    pads = [d for d in present if d["kind"] in ("xinput_pad", "hid_gamepad") and not d.get("problem")]
    broken_pads = [d for d in present if d["kind"] in ("xinput_pad", "hid_gamepad", "xinput_receiver")
                   and d.get("problem")]
    receivers = [d for d in present if d["kind"] == "xinput_receiver" and not d.get("problem")]
    usb_fail = [d for d in present if d["kind"] == "usb_failed"]
    ghosts = [d for d in devices if not d.get("present") and d["kind"] in ("xinput_pad", "hid_gamepad",
                                                                          "xinput_receiver")]
    past_fail = [d for d in devices if not d.get("present") and d["kind"] == "usb_failed"]
    xi_slots = [i for i, ok in enumerate(xinput.get("slots") or []) if ok]
    sdl = sdl or []
    xpads = [d for d in pads if d["kind"] == "xinput_pad"]
    hpads = [d for d in pads if d["kind"] == "hid_gamepad"]
    pad_ports = {_port_of(d) for d in devices if d["kind"] in ("xinput_pad", "xinput_receiver")}

    hints: List[str] = []
    status, mode, headline = "not_found", None, "No controller found - keyboard active"
    if xi_slots or xpads or hpads or sdl:
        status = "ready"
        if xi_slots or xpads:
            mode = "xinput"
            nm = xpads[0]["name"] if xpads else "Xbox-compatible controller"
            slot = f" (XInput slot {xi_slots[0]})" if xi_slots else ""
            headline = f"{nm} connected{slot}"
            hints.append("Ready: the controller works in X-input mode (recommended).")
            bat = (xinput.get("battery") or [None] * 4)[xi_slots[0]] if xi_slots else None
            if bat and bat not in ("wired", "disconnected", "unknown"):
                hints.append(f"Controller battery: {bat}.")
                if bat.endswith("/low") or bat.endswith("/empty"):
                    hints.append("Batteries are low: replace or charge them before the session.")
            if xpads and not xi_slots:
                hints.append("The receiver is present but no XInput slot reports a controller: turn the "
                             "controller on / press HOME, check the batteries, keep it within 1-2 m.")
                status, headline = "receiver_no_pad", f"{nm} receiver found, controller not reporting"
        else:
            mode = "dinput"
            nm = (sdl[0]["name"] if sdl else hpads[0]["name"])
            headline = f"{nm} connected (D-input / generic HID)"
            hints.append("The controller is in D-input mode (generic HID game controller). It works with the "
                         "generic layout; if buttons are mixed up use Controller Test > Learn mapping, or hold "
                         "HOME about 5 s to switch the pad to X-input.")
        if usb_fail:
            hints.append(f"Another USB device on {_nice_location(usb_fail[0].get('location'))} failed to start "
                         "(Code 43). If that is a second receiver, replug it into a different port.")
        if past_fail and not usb_fail:
            same = [d for d in past_fail if _port_of(d) in pad_ports]
            if same:
                hints.append("Note: Windows recorded an earlier USB failure (Code 43, 'Device Descriptor Request "
                             f"Failed') on {_nice_location(same[0].get('location'))}, the same port as the "
                             "controller. It is working now; if it happens again, replug the receiver into a "
                             "different USB port directly on the laptop (no hub).")
    elif usb_fail:
        status = "usb_error"
        d = usb_fail[0]
        same_port = _port_of(d) in pad_ports
        where = _nice_location(d.get("location"))
        headline = "Controller receiver not recognised by Windows (Code 43)"
        hints.append(f"Windows sees a USB device on {where} that failed to start: '{d.get('name') or 'Unknown USB Device'}'"
                     f" (problem code {d.get('problem') or 43}). "
                     + ("It is on the same USB port where the Xbox 360 controller receiver was seen before, so it "
                        "is almost certainly the gamepad dongle. " if same_port else
                        "If the gamepad dongle is plugged in, this is very likely it. ")
                     + "This is a USB-level fault (power / port / dongle), not an app problem.")
        hints.append("Unplug the receiver, wait 5 seconds, then plug it into a different USB port, preferably "
                     "directly on the laptop - avoid USB hubs, docks and extension cables.")
        hints.append("Then turn the controller on (press HOME) and wait until its LED stops blinking.")
        hints.append("Still Code 43? Shut the laptop down fully (not restart), unplug the charger for 30 s, boot "
                     "and replug. In Device Manager > Universal Serial Bus controllers you can also uninstall "
                     "'Unknown USB Device (Device Descriptor Request Failed)' and replug.")
        hints.append("If it fails on every port and on another PC, the dongle itself is faulty.")
    elif broken_pads:
        status = "driver_error"
        d = broken_pads[0]
        headline = f"{d['name']} has a driver problem (Code {d.get('problem')})"
        hints.append(f"Windows reports: {PROBLEM_TEXT.get(d.get('problem'), 'problem code %s' % d.get('problem'))}.")
        hints.append("Unplug the receiver, wait 5 s, plug it into another USB port. If the problem stays, uninstall "
                     "the device in Device Manager and replug so Windows reinstalls the Xbox 360 driver.")
    elif receivers:
        status = "receiver_no_pad"
        headline = f"{receivers[0]['name']} found, no controller paired"
        hints.append("The wireless receiver is present but no controller is connected: turn the controller on "
                     "(press HOME), check the batteries, and pair it if needed.")
    else:
        if ghosts:
            g = ghosts[0]
            hints.append(f"No controller is plugged in right now. Windows remembers '{g['name']}' last seen on "
                         f"{_nice_location(g.get('location'))}, so the drivers are installed: plug the receiver "
                         "back in (directly on the laptop, not via a hub), then turn the controller on / press HOME.")
        else:
            hints.append("No game controller or receiver found. Plug the USB receiver in directly on the laptop, "
                         "then turn the controller on (press HOME).")
        hints.append("Check the controller batteries: a dead pad cannot pair with its receiver.")
    if status != "ready" or mode == "dinput":
        # the Code-43 hints already say "turn it on / press HOME"
        hints.extend(REDGEAR_HINTS[1:] if status == "usb_error" else REDGEAR_HINTS)
    if status != "ready":
        hints.append("Meanwhile the keyboard works: W/S walk, A/D strafe, Q/E turn, Space ARM, M MODE, "
                     "Backspace E-STOP.")
    return {"status": status, "ok": status == "ready", "mode": mode, "headline": headline, "hints": hints,
            "present": present, "pads": pads, "usb_failures": usb_fail, "ghosts": ghosts,
            "past_failures": past_fail, "xinput_slots": xi_slots}


# ----------------------------------------------------------------------------
# public API
# ----------------------------------------------------------------------------
def diagnose_controllers(sdl_devices: Optional[List[Dict[str, Any]]] = None, *, use_powershell: bool = True,
                         budget_s: float = 2.8) -> Dict[str, Any]:
    """Scan Windows for controllers and explain the situation.

    ``sdl_devices``: optional ``GamepadManager.sdl_devices()`` taken on the main thread.
    Never raises; always returns within about ``budget_s`` (PowerShell is the only slow part
    and runs with a hard timeout). Safe to call from a worker thread.
    """
    t0 = time.perf_counter()
    errors: List[str] = []
    sources: Dict[str, str] = {}
    if sys.platform != "win32":
        xi = {"available": False, "slots": [False] * 4}
        res = classify([], xi, sdl_devices)
        res.update({"status": "ready" if sdl_devices else "unsupported", "platform": sys.platform,
                    "devices": [], "xinput": xi, "sdl": sdl_devices, "errors": [], "sources": {},
                    "elapsed_s": round(time.perf_counter() - t0, 3)})
        res["ok"] = res["status"] == "ready"
        if not sdl_devices:
            res["headline"] = "Controller diagnostics are Windows-only"
        return res

    devices: List[Dict[str, Any]] = []
    try:
        devices = _registry_devices(errors)
        sources["registry"] = "ok"
    except Exception as e:     # pragma: no cover
        errors.append(f"registry: {e}")
        sources["registry"] = "error"
    cm = _CfgMgr()
    sources["cfgmgr32"] = "ok" if cm.ok else "unavailable"
    for d in devices:
        s = cm.status(d["instance_id"])
        if s is None:
            d["present"], d["problem"] = None, None
        else:
            d["present"], d["problem"] = s[0], (s[1] or None)
    xi = _xinput_scan()
    sources["xinput"] = "ok" if xi.get("available") else "unavailable"

    cim = None
    if use_powershell:
        cim = _powershell_cim(budget_s - (time.perf_counter() - t0) - 0.1, errors)
        sources["powershell"] = "ok" if cim is not None else "failed"
    else:
        sources["powershell"] = "skipped"
    if cim:
        by_id = {d["instance_id"].upper(): d for d in devices}
        for c in cim:
            did = str(c.get("DeviceID") or "")
            code = c.get("ConfigManagerErrorCode")
            rec = by_id.get(did.upper())
            if rec is not None:
                rec["present"] = True
                if c.get("Name"):
                    rec["name"] = c["Name"]
                if code:
                    rec["problem"] = int(code)
                rec["cim_status"] = c.get("Status")
            else:
                bus = did.split("\\", 1)[0].upper()
                if bus not in ("USB", "HID"):
                    continue
                new = {"instance_id": did, "hwid": did.split("\\")[1] if "\\" in did else did,
                       "name": c.get("Name") or "", "desc_raw": c.get("Name") or "", "service": c.get("Service") or "",
                       "location": "", "bus": bus, "present": True, "problem": int(code) if code else None,
                       "cim_status": c.get("Status")}
                kind = _classify_kind(new)
                if kind or code:
                    new["kind"] = kind or ("usb_failed" if code == CM_PROB_FAILED_POST_START else "other_error")
                    if new["kind"] != "other_error":
                        devices.append(new)
    for d in devices:
        if d.get("present") is None:               # cfgmgr32 unavailable and not in CIM
            d["present"] = False if cim is not None else None
        d.pop("desc_raw", None)

    res = classify([d for d in devices if d.get("present") is not None], xi, sdl_devices)
    res.update({"platform": sys.platform, "devices": devices, "xinput": xi, "sdl": sdl_devices,
                "errors": errors, "sources": sources, "elapsed_s": round(time.perf_counter() - t0, 3)})
    return res


def diagnose_in_background(callback: Optional[Callable[[Dict[str, Any]], None]] = None,
                           sdl_devices: Optional[List[Dict[str, Any]]] = None, **kw) -> Future:
    """Run :func:`diagnose_controllers` in a daemon thread. Returns a Future (``.done()``,
    ``.result()``); ``callback(result)`` is also called from the worker thread."""
    fut: Future = Future()

    def work():
        try:
            r = diagnose_controllers(sdl_devices, **kw)
        except Exception as e:   # pragma: no cover - diagnose never raises, but be safe
            r = {"status": "error", "ok": False, "headline": f"Diagnostics failed: {e}", "hints": [],
                 "errors": [str(e)]}
        fut.set_result(r)
        if callback is not None:
            try:
                callback(r)
            except Exception:
                pass
    threading.Thread(target=work, name="controller-doctor", daemon=True).start()
    return fut


def format_report(r: Dict[str, Any]) -> str:
    """Human-readable multi-line report."""
    lines = [f"Controller status: {r.get('status')}  -  {r.get('headline')}"]
    xi = r.get("xinput") or {}
    if xi:
        slots = ", ".join(f"{i}:{'connected' if ok else '-'}" for i, ok in enumerate(xi.get("slots") or []))
        lines.append(f"XInput ({xi.get('dll') or 'n/a'}): {slots}")
    if r.get("sdl") is not None:
        for s in r["sdl"]:
            lines.append(f"SDL #{s.get('index')}: {s.get('name')}  guid={s.get('guid')}  "
                         f"controller={s.get('is_controller')}")
    for d in r.get("devices", []):
        st = "present" if d.get("present") else "not present (ghost)"
        if d.get("problem"):
            st += f", PROBLEM CODE {d['problem']}"
        lines.append(f"  [{d.get('kind')}] {d.get('name')}  {d.get('instance_id')}  {d.get('location') or ''}  -> {st}")
    lines.append("Hints:")
    for h in r.get("hints", []):
        lines.append(f"  - {h}")
    if r.get("errors"):
        lines.append("Diagnostics notes: " + "; ".join(r["errors"]))
    lines.append(f"(scan took {r.get('elapsed_s')} s; sources: {r.get('sources')})")
    return "\n".join(lines)


if __name__ == "__main__":     # python -m hexapod_twin.input.doctor [--json] [--sdl]
    sdl = None
    if "--sdl" in sys.argv:
        from .gamepad import GamepadManager
        sdl = GamepadManager().sdl_devices()
    rep = diagnose_controllers(sdl)
    if "--json" in sys.argv:
        print(json.dumps(rep, indent=2, default=str))
    else:
        print(format_report(rep))

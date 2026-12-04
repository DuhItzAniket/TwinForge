# Changelog

All notable changes to TwinForge are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the project uses
[Semantic Versioning](https://semver.org/).

## [1.0.0] - 2026-12-04

The first public release.

### Robotics core
- Firmware-faithful Python port of the Hexapod H1 Arduino controller:
  - the OFF / STAND_UP / ACTIVE / SIT_DOWN / LOWBATT state machine;
  - heading PID with derivative-on-measurement and anti-windup;
  - complementary filter;
  - autonomous FORWARD / TURN / BACKUP behaviour with 3-tick IR debounce;
  - tripod gait;
  - radio-loss and low-battery failsafes.
- Closed-form 3-DOF leg IK, checked against MuJoCo forward kinematics to about 0.0001 mm.
- Morphology support: 4, 6 or 8 legs with 2 or 3 DOF from a JSON robot definition.
- A PID auto-tuner (grid search plus parallel Nelder–Mead).
- A bit-identical regression baseline for the canonical runs.

### Simulator app
- A Windows application with a main menu, Robot Library, settings and controller setup.
- The MuJoCo 4 Filament PBR renderer, with an automatic fallback to the classic renderer.
- Seven procedural worlds: Robotics Lab Arena, Meadow, Pine & Oak Forest, Rocky Highlands, Tropical
  Beach, Dune Desert and Mars Analogue (Mars gravity).
- Gamepad support (XInput and DirectInput) with rumble and remapping, plus keyboard and mouse.
- Drive / Sensors / Systems HUD pages, a minimap, IR beams drawn in 3D, screenshots and video recording.
- Procedural sound: surface-dependent footsteps, servo load whine, events and ambience for each world.
- An accelerated buck-converter failure scenario.

### Engineering physics
- Actuator profiles (MG995, MG996R, DS3218, DS3225, AX-12A, XL430-W250, custom) with
  voltage-dependent torque and speed, current, deadband and command latency.
- A power system: battery sag from the C rating, regulators with current limits, split servo rails,
  and an energy ledger.
- A 44-node whole-robot thermal network that includes the enclosure air, with optional physical
  consequences.

### Sensors and hardware
- 16 simulated sensor types and a drop-in plugin API, with an example MQ-135 gas-sensor plugin.
- Sensor Lab: a dashboard showing every sensor live.
- A hardware catalogue of 57 parts, a validator (mass, current, heat, I²C conflicts, pins, UARTs, RAM)
  and a bill of materials.

### Studio
- A robot configurator with *Calibrate & Validate*, auto-tune, `Config.h` and MJCF export, and the
  Hardware & Sensors tab.

### Tooling
- A results generator for every figure and `metrics.json`.
- 288 tests.
- A PyInstaller and Inno Setup installer build.

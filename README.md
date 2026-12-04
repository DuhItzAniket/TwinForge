<div align="center">

<img src="docs/images/banner.png" alt="TwinForge: Robotics Digital Twin Studio" width="100%"/>

<br/>

[![Tests](https://github.com/DuhItzAniket/TwinForge/actions/workflows/tests.yml/badge.svg)](https://github.com/DuhItzAniket/TwinForge/actions/workflows/tests.yml)
[![Release](https://img.shields.io/github/v/release/DuhItzAniket/TwinForge?color=D4A64A&label=release)](https://github.com/DuhItzAniket/TwinForge/releases)
[![License: MIT](https://img.shields.io/badge/license-MIT-232F3A.svg)](LICENSE)
![Python](https://img.shields.io/badge/python-3.11-3776AB?logo=python&logoColor=white)
![MuJoCo](https://img.shields.io/badge/MuJoCo-4.0.1-0B7285)
![Platform](https://img.shields.io/badge/platform-Windows%2010%20%7C%2011-0078D6?logo=windows&logoColor=white)
![Arduino](https://img.shields.io/badge/firmware-Arduino%20Mega%202560-00979D?logo=arduino&logoColor=white)

**A physics-based digital twin studio for legged robots: design a robot, run its real firmware logic in<br/>
MuJoCo, drive it with a gamepad through realistic worlds, and validate actuators, power, heat and<br/>
sensors before a single part is bought.**

[Download for Windows](https://github.com/DuhItzAniket/TwinForge/releases/latest) ·
[Features](#-features) ·
[Screenshots](#-screenshots) ·
[Architecture](#-architecture) ·
[Results](#-results) ·
[Getting started](#-getting-started) ·
[Roadmap](#-roadmap)

<img src="docs/media/twinforge_meadow.webp" alt="TwinForge: the hexapod avoiding a boulder in the Meadow world" width="88%"/>

<sub>Live capture of TwinForge: the hexapod walks autonomously, the IR sensor detects a boulder and the heading PID turns it 60°.</sub>

</div>

---

## The story

TwinForge started as the control system for a real robot: **Hexapod H1**, an 18-servo hexapod with an
Arduino Mega 2560, MG995 servos, an MPU6050 IMU feeding a heading PID, two IR sensors for obstacle
avoidance, and an NRF24 radio remote with manual and autonomous modes.

The robot walked. Then its 20 A buck converter, sealed inside the 3D-printed body shell, **overheated
and failed**. Instead of stopping there, I rebuilt the robot as a **digital twin**:

1. **Same robot.** The measured leg geometry, mass and servo data go into a MuJoCo model.
2. **Same brain.** A line-by-line Python port of the firmware runs it: state machine, heading PID,
   complementary filter, tripod gait, inverse kinematics and failsafes.
3. **Same failure, explained.** A thermal model of the buck converter and the closed shell reproduces
   the overheating and shows the fix (vents and a 30 mm fan). Then it finds the *next* weak point
   before it happens: the leg servo windings.

That twin grew into **TwinForge**: a general digital-twin studio where a robot is a configuration
file, and actuators, power electronics, heat and sensors are all simulated and validated together.

> [!NOTE]
> Everything TwinForge shows is a **simulation**. Results are model outputs built on typical
> datasheet values. Thermal and power figures are marked as *model estimates* everywhere they appear.

---

## ✨ Features

<table>
<tr>
<td width="50%" valign="top">

**🦿 Firmware-faithful robotics core**
- A line-by-line port of the Arduino firmware loop: modes, heading PID, IR state machine, failsafes
- Closed-form 3-DOF inverse kinematics, checked against MuJoCo forward kinematics (≈ 0.0001 mm)
- Tripod gait, complementary filter, staggered servo power-up, low-battery lock
- PID auto-tuner (parallel Nelder–Mead)
- Bit-identical regression baseline: refactors can't silently change the robot

</td>
<td width="50%" valign="top">

**🎮 Real-time simulator app**
- MuJoCo 4 physics with the **Filament** PBR renderer: soft shadows, image-based lighting, fog, bloom
- **7 stylised worlds:** Robotics Lab, Meadow, Forest, Rocky Highlands, Beach, Desert, Mars (3.72 m/s²)
- Xbox-style **gamepad** support (XInput and DirectInput) with rumble, plus keyboard and mouse
- Drive / Sensors / Systems HUD pages, minimap, IR beams in 3D, video recording
- Procedural sound: different footsteps for each surface, servo whine, ambience per world

</td>
</tr>
<tr>
<td valign="top">

**⚡ Engineering physics**
- **Actuators:** MG995, MG996R, DS3218, DS3225, Dynamixel AX-12A/XL430 or custom. Each has voltage-dependent torque and speed, current, deadband and command latency
- **Power:** battery sag from the C rating, buck/UBEC regulators with current limits, split rails, an energy ledger
- **Heat:** a 44-node thermal network covering every servo, the regulators, LiPo, MCU, wiring and **shell air**
- Optional coupling: voltage sag and heat derate torque, and failures cut the rail

</td>
<td valign="top">

**🛰️ Extensible sensors and hardware validation**
- **16 simulated sensors:** IR/ToF ring, ultrasonic, 2D LiDAR, compass, GPS, barometer, thermal/RGB/depth cameras, foot force, servo feedback, power monitor, 9-axis IMU, radio link
- **Drop-in plugins:** a new sensor is one Python file
- **Sensor Lab:** a ground-station dashboard with every sensor live
- **Hardware checker** with 57 catalogued parts: mass, current budget, regulator heat, I²C address conflicts, pin/UART budget, bill of materials

</td>
</tr>
<tr>
<td valign="top">

**🛠️ TwinForge Studio (configurator)**
- Define any legged robot: number of legs, DOF, link lengths, joint limits, mass, servos, gait, PID
- *Calibrate & Validate* with 15 automatic engineering checks
- Export firmware `Config.h` and MJCF; launch the robot in the simulator or Sensor Lab

</td>
<td valign="top">

**🧩 Built like a product**
- One-click Windows installer, Start-menu and desktop shortcuts, no console window
- **Robot Library:** Hexapod H1, Hexapod Mk2 (virtual prototype), Quadruped, Octopod, Custom
- 288 automated tests (280 fast + 8 slow)
- Arduino firmware for the robot and the NRF24 remote included

</td>
</tr>
</table>

---

## 📸 Screenshots

<table>
<tr>
<td width="50%"><img src="docs/images/menu.jpg" alt="Main menu"/><br/><sub><b>Main menu.</b> Active project, world carousel, modes and tools.</sub></td>
<td width="50%"><img src="docs/images/drive_meadow.jpg" alt="Drive page"/><br/><sub><b>Drive page.</b> Heading PID dial, attitude, IR sensors, power and buck temperature, minimap.</sub></td>
</tr>
<tr>
<td><img src="docs/images/page_systems.jpg" alt="Systems page"/><br/><sub><b>Systems page.</b> Live power tree, 18-joint actuator table, component temperatures and events.</sub></td>
<td><img src="docs/images/page_sensors.jpg" alt="Sensors page"/><br/><sub><b>Sensors page.</b> Mk2 sensor payload: thermal, RGB and depth cameras, LiDAR, GPS, IMU and more.</sub></td>
</tr>
<tr>
<td><img src="docs/images/failure_scenario.jpg" alt="Failure scenario"/><br/><sub><b>Failure scenario.</b> The buck converter overheats in the sealed shell and the servo rail is lost (accelerated time).</sub></td>
<td><img src="docs/images/pid_off_drift.jpg" alt="PID off"/><br/><sub><b>PID off.</b> One button disables heading hold, so the drift caused by servo imperfections becomes visible.</sub></td>
</tr>
<tr>
<td><img src="docs/images/studio_hardware.jpg" alt="Studio hardware tab"/><br/><sub><b>Studio, Hardware & Sensors.</b> Choose actuators, battery, regulators and sensors, with live validation.</sub></td>
<td><img src="docs/images/hardware_validation.jpg" alt="Hardware validation"/><br/><sub><b>Hardware validation.</b> Finds real wiring problems, such as an INA219 at 0x40 colliding with a PCA9685.</sub></td>
</tr>
<tr>
<td><img src="docs/images/robot_library.jpg" alt="Robot library"/><br/><sub><b>Robot Library.</b> The legged robots available today, plus the roadmap.</sub></td>
<td><img src="docs/images/controller_setup.jpg" alt="Controller setup"/><br/><sub><b>Controller setup.</b> Live pad view, rumble test, remapping and USB diagnostics.</sub></td>
</tr>
</table>

### 🌍 Worlds

Seven procedurally generated worlds, each with uneven terrain, natural obstacles for the IR sensors,
painted skies and its own ambience:

| | | | |
|:-:|:-:|:-:|:-:|
| <img src="digital_twin/hexapod_twin/app/assets/heroes/lab.jpg" width="230"/><br/>**Robotics Lab Arena** | <img src="digital_twin/hexapod_twin/app/assets/heroes/grassland.jpg" width="230"/><br/>**Meadow** | <img src="digital_twin/hexapod_twin/app/assets/heroes/forest.jpg" width="230"/><br/>**Pine & Oak Forest** | <img src="digital_twin/hexapod_twin/app/assets/heroes/mountain.jpg" width="230"/><br/>**Rocky Highlands** |
| <img src="digital_twin/hexapod_twin/app/assets/heroes/beach.jpg" width="230"/><br/>**Tropical Beach** | <img src="digital_twin/hexapod_twin/app/assets/heroes/desert.jpg" width="230"/><br/>**Dune Desert** | <img src="digital_twin/hexapod_twin/app/assets/heroes/mars.jpg" width="230"/><br/>**Mars Analogue** (3.721 m/s²) | <img src="docs/media/lab_ir_avoidance.webp" width="230"/><br/>**IR avoidance in the Lab** |

---

## 🏗️ Architecture

```mermaid
flowchart TB
    CFG["<b>Robot definition</b><br/>legs · links · servos · gait · PID (JSON)"]
    HW["<b>Hardware profile</b><br/>actuators · battery · regulators · sensors"]
    W["<b>Worlds</b><br/>terrain · obstacles · lighting · sound"]
    MB["<b>Model builder</b><br/>config + world → MuJoCo model"]
    MJ["<b>MuJoCo 4 physics</b><br/>2 ms step · contacts · torque-limited servos"]
    FW["<b>Firmware port · 50 Hz</b><br/>IK · tripod gait · heading PID · IR state machine"]
    SYS["<b>Systems</b><br/>actuators · power tree · 44-node thermal"]
    SEN["<b>Sensors</b><br/>16 types + drop-in plugins"]
    APP["<b>TwinForge app</b><br/>Filament renderer · HUD · gamepad · sound"]
    STU["<b>TwinForge Studio</b><br/>configure · validate · export Config.h"]
    LAB["<b>Sensor Lab</b><br/>ground-station dashboard"]
    RES["<b>Results</b><br/>figures · metrics · tests"]

    STU --> CFG & HW
    CFG --> MB
    W --> MB
    MB --> MJ
    FW -- "joint targets" --> MJ
    MJ -- "IMU · IR · contacts" --> FW
    HW --> SYS & SEN
    MJ --> SYS & SEN
    SYS --> APP
    SEN --> APP & LAB
    MJ --> APP & RES

    classDef core fill:#232F3A,stroke:#D4A64A,color:#ffffff
    classDef ui fill:#D4A64A,stroke:#232F3A,color:#1b1b1b
    class MJ,FW,SYS,SEN,MB core
    class APP,STU,LAB,RES ui
```

<details>
<summary><b>More diagrams:</b> platform layers, control loop, state machine, gait, kinematics, electronics</summary>

| | |
|:-:|:-:|
| <img src="docs/diagrams/platform_layers.png" width="420"/><br/>Platform layers | <img src="docs/diagrams/twinforge_architecture.png" width="420"/><br/>App and simulation architecture |
| <img src="docs/diagrams/control_loop.png" width="420"/><br/>50 Hz control loop | <img src="docs/diagrams/state_machine.png" width="420"/><br/>Autonomous and safety state machines |
| <img src="docs/diagrams/gait_tripod.png" width="420"/><br/>Tripod gait | <img src="docs/diagrams/leg_kinematics.png" width="420"/><br/>Leg kinematics |
| <img src="docs/diagrams/system_architecture.png" width="420"/><br/>Robot electronics | <img src="docs/diagrams/power_distribution.png" width="420"/><br/>Power distribution |
| <img src="docs/diagrams/body_layout.png" width="420"/><br/>Body layout and coxa pivots | <img src="docs/diagrams/gamepad_mapping.png" width="420"/><br/>Gamepad mapping |

<img src="docs/diagrams/pid_equations.png" width="860"/>

</details>

---

## 📊 Results

All numbers come from `digital_twin/scripts/generate_results.py` (see
[`digital_twin/results/METRICS.md`](digital_twin/results/METRICS.md)). They are **simulation results**.

| Test | Result |
|---|---|
| **Heading PID**, 20 s straight walk | Heading error **18.9° → 0.07°** with the PID on (99.6 % less), lateral drift 198 → 40 mm |
| **60° autonomous turn** | Rise 2.66 s · settling 3.6 s · overshoot 1.9° · steady-state error 0.8° |
| **Autonomous obstacle course** | 120 s · **7 avoidance manoeuvres** · 5.24 m walked · **0 body contacts** |
| **Servo rail current** | 5.4 A standing · 10.6 A walking (13.9 A peak) · about 19 min of walking per 2200 mAh pack |
| **Morphology** (15 s walk) | Quadruped 0.38 m · Hexapod 1.07 m · Octopod 1.07 m, all from the same code |
| **PID auto-tune** | Kp 2.30 · Ki 0 · Kd 0.082, cost 10.6 % lower than the firmware gains |
| **Real-time factor** | ≈ 32× headless · steady 1.0× in the app at 60+ fps (RTX 4050 laptop) |

<table>
<tr>
<td width="50%"><img src="digital_twin/results/fig_pid_on_off.png"/><br/><sub>Heading PID on vs off.</sub></td>
<td width="50%"><img src="digital_twin/results/fig_auto_arena_map.png"/><br/><sub>Autonomous run: path coloured by behaviour state.</sub></td>
</tr>
<tr>
<td><img src="digital_twin/results/fig_buck_thermal.png"/><br/><sub><b>Why the buck converter failed</b> (model estimate): sealed shell vs vents vs fan.</sub></td>
<td><img src="digital_twin/results/fig_component_thermal.png"/><br/><sub>Whole-robot heating: every component over a 20-minute session.</sub></td>
</tr>
<tr>
<td><img src="digital_twin/results/fig_actuator_comparison.png"/><br/><sub>Actuator comparison on this robot: torque margin, current, heat, latency.</sub></td>
<td><img src="digital_twin/results/fig_power_tree.png"/><br/><sub>Power flow while walking, battery → regulators → servos, with losses.</sub></td>
</tr>
</table>

### What the twin found

- **The failure.** In the sealed shell the SZBK buck converter reaches about 95 °C after 20 minutes of
  walking and keeps climbing. A stalled servo, legs pushing at the 15 A current limit, or a jam with the
  current-limit knob at maximum take it to 120 °C in about 24, 16 and 8 minutes. A 30 mm fan with
  vents holds it at about 46 °C.
- **The next failure.** The hottest femur servo winding reaches about 102 °C whether the shell is vented
  or not, because the leg servos sit outside the shell. The next upgrade is higher-torque servos, not
  more cooling.
- **A firmware timing issue.** `powerUpServos()` blocks the loop for about 1.1 s, so the first stand-up
  step jumps and briefly draws more current than the regulator can supply.

---

## 🛰️ Sensor suite

The **Hexapod Mk2** virtual prototype carries a full simulated payload. Each sensor uses a noise model
built from typical datasheet values:

| Sensor | Example part | Outputs |
|---|---|---|
| IR / ToF ring (8×) | VL53L0X, Sharp GP2Y0A21 | 360° proximity |
| Ultrasonic | HC-SR04 | Range, echo noise |
| 2D LiDAR | RPLIDAR A1 | Rotating 360° scan (`mj_multiRay`) |
| Magnetometer | QMC5883L | Tilt-compensated heading, hard/soft-iron distortion |
| GNSS | u-blox NEO-6M | WGS84 lat/lon, correlated error, HDOP, NMEA |
| Barometer | BME280 | ISA pressure, altitude, humidity |
| Temperatures | DS18B20 + NTC | Ambient, buck, 18-servo heat map |
| Thermal camera | MLX90640 (32×24) | False-colour heat image |
| RGB / depth camera | Pi Camera v2 / RealSense D435 | Robot point of view, depth with z² noise |
| Foot force (6×) | FSR-402 | Per-foot load, gait timeline, centre of pressure |
| Servo feedback | Dynamixel-class | Position, load, temperature per joint |
| Power monitor | INA219 | Rail V / I / P, state of charge |
| 9-axis IMU | BNO055 | Fused orientation |
| Radio link | NRF24L01+PA+LNA | RSSI, packet loss against distance and obstacles |
| **Plugin example** | MQ-135 | Gas plume concentration, defined in [one Python file](digital_twin/plugins/sensors/example_gas_sensor.py) |

See [`digital_twin/hexapod_twin/sensors/README.md`](digital_twin/hexapod_twin/sensors/README.md) for the
models and the plugin guide.

---

## 🚀 Getting started

### Option A: Windows installer

1. Download **`TwinForge_Setup_1.0.0.exe`** from the [latest release](https://github.com/DuhItzAniket/TwinForge/releases/latest).
2. Run it. It installs per user, needs no admin rights, and creates Start-menu and desktop shortcuts.
3. Launch **TwinForge**. Plug in a gamepad first if you have one.

> Requirements: Windows 10 or 11 (64-bit) and an OpenGL 4.5 GPU. The installer is unsigned, so Windows
> SmartScreen may ask you to confirm with *More info → Run anyway*.

### Option B: from source

```powershell
git clone https://github.com/DuhItzAniket/TwinForge.git
cd TwinForge\digital_twin
py -3.11 -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python -m hexapod_twin            # main menu
```

The first launch of each world generates its textures, terrain and sound bank, which takes a few
seconds and is cached afterwards. Other useful entry points:

```powershell
.venv\Scripts\python -m hexapod_twin --world forest --mode auto      # straight into a world
.venv\Scripts\python -m hexapod_twin --studio                        # TwinForge Studio
.venv\Scripts\python -m hexapod_twin --sensor-lab --config configs\hexapod_mk2_sensors.json
.venv\Scripts\python -m pytest tests -q -m "not slow"                # test suite
.venv\Scripts\python scripts\generate_results.py                     # regenerate figures and metrics
powershell -File packaging\build_exe.ps1                             # build the .exe and installer
```

### Controls

| Action | Gamepad | Keyboard |
|---|---|---|
| Walk / strafe | Left stick | W A S D |
| Turn | Right stick X | Q / E |
| Arm: stand up / sit | **A** | Space |
| Manual ↔ autonomous | **X** | M |
| Emergency stop | **B** | Backspace |
| Camera (chase / orbit / top / cinematic / FPV) | **Y** | C (V for FPV) |
| Heading PID on/off | **LB** | P |
| IR overlay | **RB** | I |
| Body height / speed level | D-pad ↑↓ / ←→ | PgUp/PgDn · + / − |
| Turbo / precision | RT / LT | Shift / Ctrl |
| HUD page (Drive · Sensors · Systems) | BACK (hold: reset) | Tab (R: reset) |
| Pause menu | START | Esc |
| Screenshot / record video | RS click / – | F12 / F9 |

The gamepad layout deliberately mirrors the robot's physical NRF24 remote: the same sticks, an ARM
switch, a MODE switch, and speed and height potentiometers.

---

## 📁 Repository layout

```text
TwinForge/
├── digital_twin/                 TwinForge (Python package: hexapod_twin)
│   ├── hexapod_twin/
│   │   ├── app/                  main menu, simulator, HUD, settings
│   │   ├── render/               Filament / classic renderers, cameras, projection
│   │   ├── worlds/               procedural worlds (terrain, props, skies, textures)
│   │   ├── systems/              actuators, power system, thermal network
│   │   ├── sensors/              16 sensor models, Sensor Lab, dashboard
│   │   ├── hardware/             parts catalogue, validator, BOM
│   │   ├── studio/               TwinForge Studio (configurator)
│   │   ├── input/ · audio/       gamepad and sound engines
│   │   └── controller.py, simulation.py, kinematics.py, gait.py, pid.py, …
│   ├── configs/                  robot definitions (H1, Mk2, quadruped, octopod, full systems)
│   ├── plugins/sensors/          drop-in sensor plugins (example: gas sensor)
│   ├── results/                  generated figures, metrics and logs
│   ├── scripts/                  results generator, world renderer, benchmarks, tools
│   ├── packaging/                PyInstaller spec, Inno Setup installer, build scripts
│   └── tests/                    288 tests, including the bit-identical baseline
├── firmware/                     Arduino sketches
│   ├── HexapodMain/              robot controller (Mega 2560)
│   ├── RemoteController/         NRF24 remote (Uno)
│   └── ServoCalibration/         interactive servo calibration tool
└── docs/                         hardware guides, diagrams, images
```

Technical manual: [`digital_twin/README.md`](digital_twin/README.md) ·
Hardware guides: [power and wiring](docs/01_Power_and_Wiring_Architecture.md) ·
[servo calibration](docs/02_Servo_Calibration_Procedure.md) ·
[firmware bring-up and PID tuning](docs/03_Firmware_Bringup_and_PID_Tuning.md) ·
[walkthrough](docs/WALKTHROUGH.md)

---

## 🧭 Roadmap

- [x] Firmware-faithful hexapod twin with heading PID and IR autonomy
- [x] Robot configurator with validation and `Config.h` export
- [x] Filament renderer, 7 worlds, gamepad, sound, Windows installer
- [x] Actuator, power and whole-robot thermal models
- [x] Extensible sensor suite, plugin API and hardware validator
- [ ] Wheeled rovers (differential drive, rocker-bogie)
- [ ] Manipulator arms
- [ ] Multirotor drones
- [ ] Hardware-in-the-loop: stream live telemetry from the physical robot into the twin
- [ ] ROS 2 bridge

---

## ⚠️ Honest limitations

- Simulation only: no number here is a hardware measurement. Thermal, power and sensor parameters are
  typical values with stated assumptions (see `METRICS.md` and each module's README).
- Servo imperfections (offsets, gain spread) are chosen to give realistic drift, not measured per servo.
- Filament rendering needs an OpenGL 4.5 GPU. TwinForge falls back to MuJoCo's classic renderer
  automatically, with simpler visuals.
- Windows is the supported platform. The physics core is cross-platform, but the app and installer are
  only tested on Windows 11.

---

## 🙏 Acknowledgements

[MuJoCo](https://mujoco.org) and its [Filament](https://google.github.io/filament/) renderer ·
[pygame-ce](https://pyga.me) · [CustomTkinter](https://github.com/TomSchimansky/CustomTkinter) ·
[NumPy](https://numpy.org) / [SciPy](https://scipy.org) / [Matplotlib](https://matplotlib.org) ·
[Atkinson Hyperlegible](https://www.brailleinstitute.org/freefont/) font (SIL OFL) ·
[Inno Setup](https://jrsoftware.org/isinfo.php) · [PyInstaller](https://pyinstaller.org)

## 📄 License

[MIT](LICENSE) © 2026 Aniket Kumar

<div align="center"><sub>Designed and built by <a href="https://github.com/DuhItzAniket">Aniket Kumar</a></sub></div>

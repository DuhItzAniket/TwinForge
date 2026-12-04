# TwinForge

**Robotics Digital Twin Studio** · version 1.0.0 · by Aniket Kumar

*Design, simulate and validate robots before you build them.*

TwinForge is a Windows desktop platform for physics-based digital twins of robots. It is built
on MuJoCo 4 (with the Filament renderer), pygame and customtkinter. A robot is one JSON
definition; TwinForge turns it into a MuJoCo model, runs the robot's own control algorithms
against the physics, adds models of its actuators, power system, heat and sensors, and lets you
drive it with a game controller through seven simulated test worlds.

The first project is **Hexapod H1**, a real 18-servo hexapod with IMU heading PID and IR obstacle
avoidance. Its firmware (`firmware/HexapodMain/HexapodMain.ino`) is ported line by line into
the twin, so the simulated robot runs the same state machine, heading PID, complementary filter,
tripod gait, IK, IR debounce and failsafes as the hardware.

> **Honesty note.** Everything TwinForge produces is a **simulation**. No number, picture or video
> from it is a hardware measurement. Actuator, power, thermal and sensor values are typical
> datasheet values or documented estimates, labelled **SIM** / **model estimate** in the app.
> Hexapod Mk2 is a **virtual prototype**: it has not been built. The hardware video in the project
> root shows the real H1 and was recorded before its buck converter failed.

---

## Features

- **Robot Library.** Hexapod H1 (the physically built robot), Hexapod Mk2 (virtual prototype with
  16 sensors and the systems model), Quadruped, Octopod and Custom robots from the Studio. The
  active project is used by Simulate, Sensor Lab and Studio.
- **Firmware in the loop.** The controller is a port of the real firmware at 50 Hz on a 2 ms MuJoCo
  step. A baseline test keeps the H1 run bit-identical as new layers are added.
- **Hardware-in-the-loop systems model** (`hexapod_twin/systems`, opt-in per robot):
  - 6 actuator profiles (MG995, MG996R, DS3218, DS3225, Dynamixel AX-12A and XL430) with
    torque-speed against voltage, PWM-frame latency, dead band and winding heat;
  - a power tree from the LiPo through the regulators and rails to every load, with sag, losses,
    current limits and an energy ledger that closes;
  - a 44-node thermal network for the whole robot (windings, cases, converters, MCU board, wiring,
    battery and shell air), for closed, vented and fan-cooled enclosures;
  - optional coupling back into the physics: a sagging rail or a hot winding really weakens a servo.
- **Extensible sensor suite** (`hexapod_twin/sensors`): 15 built-in sensor types (2D lidar, depth,
  RGB and thermal cameras, GPS, compass, 9-axis IMU, ToF ring, ultrasonic, barometer, foot force,
  smart-servo feedback, power monitor, temperatures, radio link) plus drop-in Python plugins
  (`plugins/sensors`). Sensors are observational: they never feed the control loop.
- **Sensor Lab.** The 3D view next to a live ground-station dashboard of every sensor.
- **TwinForge Studio.** A configurator for legs, links, joints, actuators, power and sensors, with
  live geometry previews, a Calibrate & Validate report, a hardware validator (power budget, I2C
  addresses and bus load, pins, UARTs, RAM, thermal), PID auto-tune, MJCF export and a firmware
  `Config.h` export.
- **Systems Analysis.** An in-app gallery of the actuator comparison, power tree, component thermal
  and buck thermal figures, plus the hardware validation report of the active robot.
- **Seven test worlds.** Robotics Lab Arena, Meadow, Pine & Oak Forest, Rocky Highlands, Tropical
  Beach, Dune Desert and Mars Analogue (a what-if at 3.721 m/s² gravity), with rolling terrain
  (slopes ≤ 8° in the play area) and IR obstacles in every world.
- **Live HUD pages.** Drive (heading, attitude, IR, power, minimap), Sensors (the sensor dashboard)
  and Systems (power tree, 18-joint actuator table, thermal list, events), cycled with BACK / Tab.
- **Failure scenario.** An accelerated, clearly labelled replay of H1's real failure: the servo buck
  converter overheating in the closed shell, and the re-run with vents and a 30 mm fan.
- **Game controller.** XInput and generic D-input pads, a learn-mapping wizard, rumble on IR
  detections, and a full keyboard fallback.
- **Look and sound.** Filament PBR rendering with sun shadows and bloom, a stylised art direction,
  and synthesised surface-dependent footsteps and per-world ambience.

---

## Install

| How | What |
|---|---|
| **Installer** | Run `installer\TwinForge_Setup_1.0.0.exe` (project root) once. It is a per-user install into `%LOCALAPPDATA%\Programs\TwinForge`: no admin rights and no Python needed. It adds Start-menu entries **TwinForge**, **TwinForge Studio** and **TwinForge Sensor Lab**, and a **TwinForge** desktop shortcut. |
| **Built exe, not installed** | `digital_twin\dist\TwinForge\TwinForge.exe` |
| **From source** | Python 3.11 with `requirements.txt` in `digital_twin\.venv`. Double-click `digital_twin\TwinForge.bat` (no console window), or run `.venv\Scripts\python.exe -m hexapod_twin`. `HexapodTwin.bat` is kept as a shim that calls `TwinForge.bat`. |

To build the exe and the installer yourself, see `packaging\README.md`.

User data lives in `%LOCALAPPDATA%\TwinForge` (`settings.json`, `logs\hexapod_twin.log`,
`gamepad_map.json`, caches, your own `plugins\sensors\`). Data from an earlier
`%LOCALAPPDATA%\HexapodTwin` folder is copied over once on the first start. Screenshots (F12 / RS
click) and MP4 recordings (F9) go to `Documents\TwinForge` when installed, and to
`digital_twin\exports\captures` from source.

---

## Run

Start **TwinForge** from the desktop or the Start menu. The main menu shows the active project, the
world carousel, the mode (Manual / Autonomous), the graphics preset (Ultra / High / Perf. /
Classic) and the TOOLS: Sensor Lab, Studio, Systems Analysis, Controller Setup, Settings, Help,
About, Quit. Press **SIMULATE** to start.

The same arguments work with `TwinForge.exe`, `TwinForge.bat` and `python -m hexapod_twin`:

| Argument | Effect |
|---|---|
| `--project hexapod_h1\|hexapod_mk2\|quadruped\|octopod` | Choose the Robot Library project (`--config` wins). |
| `--world lab --mode auto` | Skip the menu and start the simulation. World ids: `lab grassland forest mountain beach desert mars`. |
| `--config configs\hexapod_mk2_sensors.json` | Any robot JSON. |
| `--quality ultra\|high\|performance\|classic` | Graphics preset. `classic` is the OpenGL renderer; use it if the GPU has trouble. |
| `--fullscreen` / `--windowed [--size 1920x1080]` | Window mode. |
| `--studio [--config JSON]` | Open TwinForge Studio. |
| `--sensor-lab [--config JSON] [--world forest]` | Open Sensor Lab (default robot: Hexapod Mk2). |
| `--legacy` | Open the v1 classic viewer with the virtual remote (section 2). |
| `--no-sound` | Start muted. |
| `--smoke 20 --screenshot DIR --script drive\|auto\|tour\|failure` | Automated test run: screenshots and a JSON summary, exit code 0. |

**Before a live session:** plug in the charger; plug in the gamepad dongle **before** starting
TwinForge; set the projector to **Duplicate** (Win + P) before starting; check the pad under
**Controller Setup**. The [walkthrough](../docs/WALKTHROUGH.md) gives a step-by-step tour.

---

## Controls

The gamepad mapping mirrors H1's real NRF24 remote: a pad fills exactly the same `Command` packet
as the radio did.

| Gamepad | Keyboard | Action | Real remote |
|---|---|---|---|
| Left stick | W/S, A/D | walk forward/back, strafe | left joystick |
| Right stick X | Q/E | turn | right joystick X |
| Right stick Y | mouse right-drag / wheel | camera tilt / zoom | - |
| **A** | Space | ARM: stand up / sit down | ARM switch |
| **X** | M | MODE: manual / autonomous | MODE switch |
| **B** | Backspace | E-STOP (disarm now) | ARM off |
| **Y** | C | camera: chase, orbit, top, cinematic, FPV | - |
| D-pad ↑/↓ | PageUp/PageDown | body height | pot 2 |
| D-pad ←/→ | + / - | speed level 1-5 (time-lapse factor in the failure scenario) | pot 1 |
| RT (hold) | Shift | turbo (full speed) | pot 1 |
| LT (hold) | Ctrl | precision (halves the sticks) | - |
| LB | P | heading PID on/off (watch the drift) | (gain 0) |
| RB | I | IR beam overlay | - |
| BACK (tap) | Tab / Shift+Tab | next / previous HUD page: Drive, Sensors, Systems | - |
| BACK (hold 1 s) | R | reset the robot to the spawn point (also in the pause menu) | power cycle |
| START | Esc | pause menu: worlds, mode, HUD page, camera, quality, overlays, sound, failure scenario, systems model, reset, record, help | - |
| LS click / RS click | H / F12 | toggle HUD / screenshot | - |
| - | F9 / F11 / F1 | record MP4 / fullscreen / show hints | - |

**Sensor Lab:** A/Space arm, X/M mode, WASD or the stick to walk, Y/C camera, T thermal view,
F5 CSV log, F12 screenshot, H dashboard, Esc quit.

**Supported pads:** XInput pads (a RedGear pad shows up as "Xbox 360 Controller for Windows") and
generic D-input pads with a fallback layout. The **Learn mapping** wizard in *Controller Setup*
saves your own layout to `%LOCALAPPDATA%\TwinForge\gamepad_map.json`. If no pad is found, the same
screen lists Windows diagnostics, for example *Code 43* (Windows did not recognise the receiver):
unplug it, wait 5 s, try another USB port, then press HOME on the pad.

---

## Architecture

TwinForge is robot-agnostic. Every robot passes through the same layers:

```
 robot definition   configs/*.json (RobotConfig): legs, links, joints, masses, hardware, sensors
        │
 model builder      model_builder.py: RobotConfig + world → MJCF (MuJoCo model)
        │
 physics + firmware MuJoCo 2 ms step  ⇄  controller.py: port of loop() at 50 Hz (IK, gait, PID, IR FSM)
        │
 actuators · power  systems/: actuator profiles, power tree, 44-node thermal network (opt-in)
 · thermal
        │
 sensors · plugins  sensors/: 15 built-in types + plugins/sensors/*.py (observational)
        │
 worlds             worlds/: 7 procedural worlds (terrain, decoration, IR obstacles, sound surfaces)
        │
 app · Studio       app/ (menu, simulator, HUD pages), render/ (Filament), input/, audio/,
                    studio/ (configurator + hardware tab), sensors/lab.py (Sensor Lab)
```

| Package | Contents |
|---|---|
| `hexapod_twin/branding.py` | product name, version, credit and colours (single source of truth) |
| `hexapod_twin/app` | main menu, Robot Library, simulator, HUD pages, overlays, logo |
| `hexapod_twin/render` | Filament renderer, quality presets, classic fallback |
| `hexapod_twin/worlds` | the world generators and caches (see `worlds/AUTHORING.md`) |
| `hexapod_twin/systems` | actuators, power system, thermal network, `RobotSystems` (see `systems/README.md`) |
| `hexapod_twin/sensors` | sensor suite, plugin discovery, Sensor Lab (see `sensors/README.md`) |
| `hexapod_twin/hardware` | parts catalogue and hardware validator used by the Studio |
| `hexapod_twin/studio` | TwinForge Studio (customtkinter) |
| `hexapod_twin/input`, `hexapod_twin/audio` | gamepad / keyboard input, synthesised sound |
| core modules | `config.py kinematics.py gait.py pid.py imu.py servo.py power.py thermal.py model_builder.py controller.py simulation.py` (sections 5-6) |

The contracts are described in `SPEC_V2.md`, `SPEC_SENSORS.md`, `SPEC_SYSTEMS.md` and
`SPEC_FINAL.md`.

---

## Roadmap

1. **Now (TwinForge 1.0):** legged robots: Hexapod H1, the Mk2 virtual prototype, quadruped, octopod
   and custom robots, with the systems model, the sensor suite, seven worlds and the Studio.
2. **Next (hardware):** rebuild H1 with the validator's fixes (a cooled buck converter, a split servo
   rail, an NTC with firmware derating) and compare the twin with the robot's 10 Hz CSV logs.
3. **Later (new robot types):** wheeled rover, robot arm and drone (shown as "Coming soon" in the
   Robot Library). They reuse the same layers; only the robot definition, the model builder and the
   controller need new parts.

---

## Credits

TwinForge is designed and built by **Aniket Kumar**. It uses MuJoCo (Apache 2.0), pygame,
customtkinter, NumPy and matplotlib; third-party notices ship in `packaging\LICENSE_NOTICE.txt`.

---

The rest of this guide is the technical reference: the classic viewer, the Studio in detail, the
results pipeline, the firmware mapping, the Python API, tests and troubleshooting.

> **Hardware failure, for reference.** The cause is confirmed: the SZBK 20 A buck converter that
> feeds H1's servos overheated inside the closed shell and failed. `results/fig_buck_thermal.png`,
> `results/fig_component_thermal.png` and `metrics.json["thermal"]` hold the twin's thermal analysis
> (model estimates).

---

## 1. Quick start from source (double-click)

All launchers are in the `digital_twin` folder. They
use the bundled Python in `.venv` and work from any working directory. No internet is needed.

| Start | What opens |
|---|---|
| **`TwinForge.bat`** | **TwinForge**, the main menu (no console window). With arguments it runs in a console, for example `TwinForge.bat --world lab --mode auto`. |
| **`run_studio.bat`** | **TwinForge Studio.** Configure a robot (legs, DOF, link lengths, joint limits, actuators, gait, PID, power, sensors), *Calibrate & Validate* it, auto-tune the PID, export `Config.h`, and launch Simulate or Sensor Lab. |
| **`TwinForge.bat --legacy`** | **Classic viewer, AUTO mode.** H1 in the obstacle arena with the virtual remote: it boots, stands up and avoids obstacles on its own. Add `--mode manual` to drive it with the virtual joysticks or W/A/S/D + Q/E. |

The Studio and the classic viewer open a black console window that shows log messages. Leave it open.
- If an app crashes, the console stays open, shows the error and waits for a key.
- Closing the app normally closes the console.
- Extra arguments are passed through, for example `TwinForge.bat --legacy --scenario terrain` or
  `run_studio.bat --config configs\octopod_example.json`.

### Before a live session
1. **Plug in the charger.** On battery, Windows throttles the CPU and GPU. The twin still
   runs in real time, but the auto-tune is slower.
2. **Connect the projector first, then start the apps.** Press **Win+P → Duplicate**.
   - Both apps size themselves to the screen when they start. They fit 1366x768 and
     1920x1080, at 100-175 % Windows scaling.
   - If you change the display while an app is open, close it and start it again.
3. Close heavy programs (browser tabs with video, Teams, and so on).
4. Do one rehearsal run of TwinForge and the Studio on the projector.
5. Fallback if anything misbehaves: play `results\twin_autonomous.mp4` and
   `results\twin_pid_on_off.mp4`, and show the screenshots in `results\screens\`.

---

## 2. The classic viewer (`TwinForge.bat --legacy`)

This is the first version of the live twin, kept as a light fallback. Two windows open, tiled
automatically: the **3-D viewer** on the left and the
**Virtual Remote & Telemetry** on the right. **Closing either window ends both.**

### What happens after start-up (same sequence as the real robot)
| time | event |
|---|---|
| 0-2 s | The robot lies on its belly with the servos off. The IMU gyro bias was calibrated while it was still. The banner says `BOOT: IMU calibrated - auto-ARM in x s`. |
| 2 s | The **ARM** switch flips on by itself. The 18 servos power up **one by one** (staggered, as in `powerUpServos()`). |
| about 4 s | The robot **stands up**. In AUTO it walks forward at 60 mm/s. |
| about 19 s | The right IR sensor sees a box. The beams turn red, the IR lamp lights, and the event `IR right -> TURN to 63` appears. The gold target arrow swings 60° and the heading PID turns the robot until the white heading line matches it. |

### The 3-D viewer
- **HUD:** mode / auto-state, state, yaw and target, heading PID, battery, servo and battery
  current, IR left/right with distance, and the radio link. It also shows the last firmware
  events, and a big banner for boot, power-up, radio-loss and pause messages. The label
  `DIGITAL TWIN | SIMULATION` is always visible.
- **Overlays:**
  - IR beams: green = clear, red = obstacle, with a hit marker.
  - Heading: a **gold** target arrow and a **white** current-heading line.
  - A gold path trail.
- **Mouse:**
  - left-drag = orbit;
  - right-drag = pan;
  - wheel = zoom;
  - Ctrl + right-drag = push the robot by hand;
  - Backspace (MuJoCo's own reset) = clean twin reset.

### Virtual Remote: controls
The remote is a drawn copy of the real Uno + nRF24 remote (`firmware/RemoteController`).
**Click it once so it has keyboard focus.**

| Control | Mouse | Key |
|---|---|---|
| Left stick: forward/back + strafe | drag the left knob (springs back) | **W / S** forward/back, **A / D** strafe |
| Right stick: turn | drag the right knob | **Q / E** turn left / right |
| SPEED pot (pot1) | drag or mouse-wheel the slider | **Up / Down** |
| HEIGHT pot (pot2, 90-130 mm) | drag or mouse-wheel the slider | **PgUp / PgDn** |
| MODE switch: MANUAL / AUTO | click | **M** |
| ARM switch: DISARM / ARM | click | **Enter** |
| Heading PID ON/OFF (twin-only button) | click | **P** |
| Push robot (22 N side kick + 3 N·m yaw) | click | **B** |
| Simulate radio loss / restore | click | **L** |
| Reset (power-cycle, re-boot) | click | **R** |
| Pause / resume | click | **Space** |
| Camera: TRACK, CHASE, CLOSE-UP, TOP, ARENA | click *View* | **C** |

The firmware's 8 % stick deadband is applied.

**Status LED and buzzer** use the exact rules of `RemoteController.ino`:
- LED off = linked and disarmed;
- LED solid = armed;
- slow blink = AUTO;
- fast blink = NO LINK;
- the buzzer chirps on a MODE or ARM change, gives a long beep when the link is lost, and
  then beeps periodically.

The panel below the remote shows the telemetry, the IR lamps (a top view of the robot with
its beam cones) and live plots of **yaw vs target** and **current** (servo rail, battery,
15 A buck limit) over the last 20 s.

### Three walkthroughs that work well
1. **Obstacle avoidance (AUTO).** Let it run to the first avoidance (about 19 s). Point at:
   - the red beams;
   - the IR lamp;
   - the gold target arrow against the white heading line;
   - the yaw-vs-target plot.
2. **Heading PID.**
   - While the robot walks (AUTO, or MANUAL holding **W**), press **B**. The kick turns it
     about 30-40° off course, and the PID steers it back within about 3-4 s.
   - Press **P** (PID OFF) and walk straight: the heading drifts about 1°/s because of the
     servo-calibration imperfections.
   - Press **P** again and it holds.
   - The firmware has no heading hold while the robot stands still in MANUAL, so push it
     while it walks.
3. **Safety.** Press **L**:
   - the link bars go red, the LED fast-blinks and the buzzer beeps;
   - after 0.5 s the robot stops and stands; after 5 s it sits down (the firmware failsafe);
   - press **L** again and it stands back up and resumes.

**R** replays the whole boot sequence. **Space** pauses while you explain.

### Command-line options
```bat
cd TwinForge\digital_twin
.venv\Scripts\python.exe -m hexapod_twin.sim_app --config configs\hexapod_default.json --scenario arena --mode auto
REM same as: TwinForge.bat --legacy --scenario arena --mode auto
```
| Option | Meaning |
|---|---|
| `--config JSON` | robot file (default `configs/hexapod_default.json`, Hexapod H1) |
| `--scenario arena\|flat\|terrain` | `arena` = 4 x 4 m room with 7 obstacles; `flat` = open floor; `terrain` = bumps and a 7° ramp |
| `--mode auto\|manual` | initial MODE switch position |
| `--arm-delay 2` | auto-ARM after N s (negative = never: you arm with Enter) |
| `--pot1 255` | initial SPEED pot |
| `--rate 1.0` | simulation speed relative to real time |
| `--seed 0` | arena layout and sensor-noise seed |
| `--beep` | play the remote's buzzer on the PC speaker |
| `--viewer-ui` | show MuJoCo's own side panels |
| `--smoke S [--screenshot DIR] [--smoke-script none\|drive\|buttons]` | self-test: run S seconds, optionally save screenshots, then exit and print a JSON summary |

---

## 3. TwinForge Studio (`run_studio.bat`, or `TwinForge.bat --studio`)

The configurator: *configure → calibrate & validate → simulate*. The window opens
maximised and scales itself to fit the screen. Use `--ui-scale 0.8` to force a smaller UI.

The header switches between two views (Ctrl+H):
- **Configurator:** the forms, previews and the Calibration & Validation report described below.
- **Hardware & Sensors:** the hardware test bench. Pick parts and sensors (presets *As built*,
  *Mk2 on the Mega*, *Mk2 recommended*), see the live validation (mass, gait torque, servo rail,
  buck hot-spot, runtime, approximate parts cost) and every blocking issue with its fix, for
  example the I2C address conflict at 0x40 between the first PCA9685 and an INA219. Both views
  share one robot configuration.

### Layout
- **Top bar:**
  - *Robot*: `Hexapod H1 (as built)` = the real robot, `Hexapod H1 + systems model`,
    `Hexapod Mk2 (virtual prototype)`, `Quadruped`, `Octopod`, or `Custom`. Editing any field
    switches to Custom.
  - **Load JSON… / Save JSON…** (Ctrl+O / Ctrl+S). The built-in presets are read-only.
- **Toolbar:**
  - **Calibrate & Validate** (F5) and **Auto-tune PID**;
  - *Scenario* (arena / flat / terrain) and the *AUTO / MANUAL* start mode;
  - **▶ Simulate** (opens TwinForge with this robot; Shift-click opens the classic viewer) and
    **Sensor Lab** (the Mk2 payload if the robot has no sensors);
  - **Export MJCF** and **Export firmware Config.h**.
- **Left: five tabs of about 75 parameters.**
  - Every field has a unit, a range and a tooltip.
  - Each field is tagged **FW** (a constant of the real firmware `Config.h`) or **SIM**
    (simulation-only).
  - The help panel at the bottom explains whichever field you hover.

  | Tab | Contents |
  |---|---|
  | Morphology | number of legs **4 / 6 / 8**; **DOF 2 / 3**; leg layout *measured* (editable mount table) or *ellipse* (body length, width, splay); link lengths; masses |
  | Joints & Servos | min/max angle per joint; **actuator profile** (MG995, MG996R, DS3218, DS3225, AX-12A, XL430 or Custom; choosing one also adjusts the link masses); stall torque, speed and current; supply voltage |
  | Gait & Stance | gait type (tripod / ripple / wave), period, step height, stride, smoothing, max turn rate; stand and sit poses; height range |
  | Control | heading PID (Kp, Ki, Kd, integral limit); body-levelling PI; autonomy (speed, turn angle, back-up, tolerance, timeout); IR sensors; loop rate |
  | Power | battery (cells, capacity, resistance, cutoff), buck efficiency and current limit, logic current; catalogue pickers for battery, servo regulator, logic regulator and enclosure; **Systems model** and **Physics coupling** switches |
- **Right: live previews**, redrawn as you type:
  - **Top view:** tripod groups A in gold and B in blue, support polygons, the
    stability-margin circle and the IR beams.
  - **Leg side view:** the reachable workspace inside the joint limits, the stand and sit
    poses, the stride and lift, and the height range.
- **Calibration & Validation report:** an overall verdict and **17 cards**, each graded
  PASS / WARN / FAIL / INFO: 12 analytic cards (the 10 static checks, **Hardware** with the
  hardware validator's verdict, and **Actuator**) and 5 physics checks. Hover a card to see its
  rule. Physics results are marked **STALE** after you change the configuration. Hardware
  FAIL/WARN items and their fixes are also listed under the cards.

  | Static (analytic, instant) | Physics (MuJoCo run, about 0.4 s) |
  |---|---|
  | **Joint limits:** stand/sit inside the limits, ≥ 5° margin | **Body sag:** measured vs commanded height, PASS < 5 % |
  | **Pose feasibility:** stand, sit, height range, swing | **Tracking error:** joint RMS walking, PASS < 3° |
  | **Femur torque:** worst static torque vs stall, PASS < 65 %, WARN < 90 % | **Measured current:** walking mean, PASS < 80 % of the buck limit |
  | **Stability margin:** walking, PASS > 15 mm | **Peak servo load:** PASS < 90 % of stall |
  | **Stride feasibility** | **Walk test:** no tip-over, tilt < 10°, enough speed |
  | **Standing current:** PASS < 60 % of the buck limit | |
  | **Walking current** | |
  | **Buck headroom:** PASS ≥ 3 A | |
  | **Runtime:** PASS ≥ 15 min | |
  | **Ground clearance:** PASS ≥ 30 mm | |
  | **Hardware:** validator verdict (power, thermal, buses, pins, compute) | |
  | **Actuator:** profile, voltage, systems model on/off (INFO) | |

  The thresholds are engineering rules of thumb. The physics check is one short run:
  stand-up, 3 s standing, then a 4 s full-speed walk on flat ground.

### Studio workflow
1. **Pick or enter a robot.** Start from `Hexapod H1 (as built)`, or type your own numbers:
   legs, DOF, link lengths, joint limits, servo. A bad value gets a red border and a
   plain-language message. Some changes are made for you:
   - choosing 4 or 8 legs on the measured layout switches to the ellipse layout;
   - 2-DOF greys out the tibia limits.
2. **Calibrate & Validate (F5).** The 12 analytic cards update instantly. The physics run
   then fills the other 5 checks, and the errors and warnings are listed below. For H1 as built
   the verdict is "1 check failed": the Hardware card flags the buck converter's thermal problem,
   which is what really happened to the robot.
3. **Auto-tune PID** (optional, about 15-20 s plugged in).
   - 60 headless physics runs on all CPU cores: a coarse grid, then a Nelder-Mead refine.
   - The convergence plot is in the *Auto-tune PID* tab.
   - The tuned Kp / Ki / Kd are written into *Control → Heading PID* (gold highlight),
     and the robot is re-validated. Use **Apply / Revert** to switch between the gains.
4. **▶ Simulate** opens TwinForge with *this* configuration; **Sensor Lab** opens the sensor view.
   - Choose the world and AUTO / MANUAL first.
   - Shift-click Simulate for the classic viewer; its log goes to `exports\sim_app_last.log`.
   - Apps you launch stay open when the Studio closes.
5. **Export.**
   - **Export MJCF:** saves the MuJoCo XML. View it with
     `.venv\Scripts\python.exe -m mujoco.viewer --mjcf="<file>"`.
   - **Export firmware Config.h:** for **6 legs x 3 DOF only**; other robots get a polite
     explanation.
     - It writes `exports\Config.h` from the structure of the real
       `firmware/HexapodMain/Config.h`, with a header that lists every changed value
       (old → new).
     - It then checks in the background that the sketch compiles for the Arduino Mega
       (arduino-cli).
     - The real firmware folder is never written to.

**Suggested 2-minute Studio walkthrough:**
1. Hexapod H1 (as built) → Calibrate: every check passes except Hardware (buck thermal FAIL).
2. Hardware & Sensors → preset *Mk2 on the Mega*: six blocking issues, including the I2C
   conflict at 0x40, each with its fix.
3. *Octopod* → Calibrate: 8 legs work, with one current WARN. **▶ Simulate** shows it walking
   and avoiding obstacles.
4. *Quadruped* + DOF = 2 → Calibrate: red FAILs explain why that design cannot walk (133 % of
   stall torque).
5. Back to H1 → **Auto-tune PID**, then **Export firmware Config.h**: it compiles for the Mega.

### Command-line options
`.venv\Scripts\python.exe -m hexapod_twin.studio.app [--config JSON] [--hardware] [--ui-scale F] [--no-zoom]`
(`--hardware` opens the Hardware & Sensors view)

Self-tests (each closes itself):
- `--smoke [--launch-smoke 6] [--launch-lab-smoke 6] [--smoke-autotune] [--autotune-evals N]`
  runs calibrate, the hardware checks, the Config.h export and compile check, the MJCF export,
  a validation check, and optionally Simulate, Sensor Lab and the auto-tune. Exit code 0 = OK.
- `--screenshot DIR` runs a scripted tour and saves
  `studio_main / studio_octopod / studio_quad_2dof_warnings / studio_autotune.png`.

---

## 4. Results for the report and slides (`scripts/generate_results.py`)
```bat
cd TwinForge\digital_twin
.venv\Scripts\python.exe scripts\generate_results.py              &REM full run, about 80 s -> results\
.venv\Scripts\python.exe scripts\generate_results.py --quick      &REM fast check, about 35 s -> results\_quick\
.venv\Scripts\python.exe scripts\generate_results.py --only pid,turn --no-video   &REM selected sections only
.venv\Scripts\python.exe scripts\generate_results.py --quick --out %TEMP%\check   &REM somewhere else
```
- **Sections:** `pid, turn, arena, power, static, gait, autotune, morph, hero, video_auto,
  video_pid`. Each section is failure-isolated. `--skip` and `--workers` are also available.
- **Same runs everywhere:** each run is stepped tick by tick and recorded, so the figures,
  renders and videos come from exactly the same simulated runs.
- **When to regenerate:** the arena path is deterministic but sensitive, so do a **full**
  run after any change to the physics or the controller. With `--only`, the existing
  `metrics.json` is merged, not replaced.

Outputs in `results/`. All are simulation, and every figure carries a "Simulation (digital
twin)" tag.

| file | content |
|---|---|
| `fig_pid_on_off.png` | heading PID ON vs OFF: heading vs time and path, 20 s straight walk with the imperfection model |
| `fig_turn_step.png` | 60° turn step: rise time, overshoot, settling, steady-state error, firmware "turn done" |
| `fig_auto_arena_map.png`, `fig_auto_timeline.png` | 120 s autonomous arena run: map with the path coloured by state, IR triggers and turn arcs; heading/target/IR timeline |
| `fig_power_*.png` | current vs time, per-joint torque use, 5 V/6 V x reach 60/100 mm study, battery runtime |
| `fig_static_workspace.png`, `fig_static_topview.png` | leg workspace and poses; top view with tripod support polygons and stability margins |
| `fig_gait_diagram.png` | commanded tripod timeline vs measured foot contacts |
| `fig_autotune.png` | auto-tune convergence; firmware vs tuned turn response |
| `render_morph_*.png` | 4-, 6- and 8-leg twins built from the configs |
| `hero_1..4_*.png` | 1920x1080 renders in the arena |
| `twin_autonomous.mp4`, `twin_pid_on_off.mp4` (+ `_poster.png`) | H.264 1280x720 30 fps videos with HUD overlays |
| `metrics.json`, `METRICS.md` | every number, with its unit and meaning |
| `manifest.json`, `data/*.csv` | file list; raw logs of the runs |
| `fig_actuator_comparison.png`, `fig_power_tree.png`, `fig_component_thermal.png` | systems model: four actuators on the same walk, the power tree while walking, whole-robot heating (`--only systems`, model estimates) |
| `fig_buck_thermal.png`, `fig_buck_losses.png` | buck converter thermal model behind the failure analysis (model estimates) |
| `worlds/` | hero, chase, wide and QA renders of the seven worlds (`scripts/render_worlds.py`) |
| `screens/` | screenshots of TwinForge, Sensor Lab and the Studio (written by the apps' `--screenshot` self-tests, not by this script) |

Headline numbers (simulation, from `results/metrics.json`):

**Heading PID, 20 s straight walk**
| | final heading error | lateral drift |
|---|---|---|
| PID ON | -0.07° | +40 mm |
| PID OFF | -18.9° | -198 mm |

**60° autonomous turn:** rise 2.7 s, overshoot 1.9°, firmware "turn done" at 3.8 s.

**120 s autonomous arena run:**
- path 5.24 m;
- 7 avoidance manoeuvres (5 turns, 2 back-ups);
- 0 collisions;
- maximum tilt 0.6°.

**Power:**
- standing 5.4 A; walking 10.6 A on average;
- runtime when walking about 19 min.

**Auto-tune:** Kp 2.30, Ki 0, Kd 0.082, a cost 10.6 % lower than the firmware gains.

---

## 5. How the twin maps to the real firmware

| Real robot / firmware | Digital twin | Notes |
|---|---|---|
| `loop()` state machine OFF → STAND_UP → ACTIVE → SIT_DOWN, LOWBATT lock | `controller.RobotController.tick()` | same states, same order of operations, 50 Hz |
| `powerUpServos()` / `powerDownServos()` | staggered actuator enable, 60 ms per servo | the 1.1 s blocking `dt` quirk is reproduced (`safety.replicate_powerup_dt`) |
| `radioUpdate()` 0.5 s / 5 s link failsafes | `Command(link=False)` per tick | the virtual remote sends a `ControlPacket` (sticks, pots, MODE, ARM) every tick |
| `sensorsUpdate()`: IR debounce (3 ticks), VBAT filter, 10.5 V / 3 s lock | `_sensors_update()` | |
| `autoBehaviour()`: FORWARD / TURN / BACKUP | `_auto_behaviour()` | ±60° turns; back up 1.5 s at 0.6x speed then -90°; done at \|e\| < 5° for 0.3 s; 8 s timeout |
| `manualControl()`: heading hold while translating | `_manual_control()` | |
| heading PID (Kp 1.2, Ki 0.15, Kd 0.05, \|I\| ≤ 8, ±20 °/s) | `pid.PID` | exact formula (tested): integral clamp, derivative on measurement |
| `imuUpdate()` complementary filter α = 0.98, yaw deadband 0.3 °/s | `imu.SimIMU` | MPU6050 model: bias, noise, 16-bit, gyro-bias calibration at boot |
| `gaitUpdate()` tripod, 1.2 s, 35 mm lift, 50 mm stride | `gait.GaitGenerator` | identical for 6 legs (tested); ripple and wave gaits added for other leg counts |
| `legIK()`, `neutralFoot()`, `writeJoint()` clamp | `kinematics.ik / neutral_foot`, joint limits | same angle conventions |
| `Config.h` constants | `configs/hexapod_default.json` (`RobotConfig`) | every firmware constant keeps its firmware value; Studio **FW** fields map 1:1 and are exported back by `firmware_export.py` |
| `RemoteController.ino` LED and buzzer logic | `sim_app.RemoteFeedback` | exact port |
| MG995 servos (11 kg·cm, 0.13 s/60° at 6 V) | MuJoCo position actuators + `servo.ServoBank` | torque limit 1.08 N·m, slew-rate limit, µs quantisation, back-EMF damping, gearbox armature and friction, per-servo calibration error |
| MPU6050 | MuJoCo gyro + accelerometer at the body centre | |
| 2x FC-51 IR (LOW = obstacle, about 20 cm) | 3-ray cone per sensor (`mj_ray`), 200 mm | sees world geoms only, never the robot itself |
| 3S LiPo 2200 mAh → 6 V / 15 A buck | `power.PowerModel` | OCV curve, internal resistance, buck efficiency; the buck limit is flagged, not enforced |

**Simulation-only parameters** (tagged SIM in the Studio):
- `servo.stall_error_deg`, `armature`, `damping`, `friction`;
- `sim.*`;
- `imperfection.*` (servo calibration offsets 1.5°, gain spread 2 %, 12 % left/right coxa
  mismatch);
- `ir.cone_*`;
- `safety.replicate_powerup_dt`.

The imperfection values were **chosen** to give a realistic drift of about 1°/s with the
PID off. They were **not measured** on the robot.

**Honest list of deviations and limits:**
- **Tibia joint axis:** it is `(0,-1,0)` in MJCF, so that +tibia = foot outward as in the
  firmware. Tests show MuJoCo and the analytic FK agree to better than 1 mm.
- **Stand-up current spike:** up to about 32 A in 20 ms averages, which is above the 15 A
  buck limit. The power model only flags it; real hardware would current-limit and stand
  up more slowly. Standing current is measured after about 3 s.
- **IR blind spot:** the two forward sensors see less sideways than the legs reach
  (0.24 m), so legs can brush a wall when walking parallel to it.
  - The canonical arena layout (`seed 0`) has 0 contacts.
  - Other seeds can show leg brushes; the torso has never touched in those runs.
- **Walking speed:** about 72 mm/s against 83 mm/s commanded (command smoothing plus foot
  slip).
- **Quadruped wave gait:** it has a 0 mm static stability margin and rocks up to 6°.
- **Gaits other than tripod** run in simulation only; the real firmware has only the tripod.

---

## 6. Architecture (for developers)

```
            Command (mirror of the radio ControlPacket: sticks, pots, MODE, ARM, link)
                │
                ▼
 ┌──────────────────────────── HexapodSim.step()  (every 20 ms = 10 x 2 ms physics) ─────────────┐
 │  sensors at loop start:  SimIMU (MPU6050 model: bias, noise, 16-bit, DLPF ≈ 20 ms average)      │
 │                          IR rays (mj_ray, 3-ray cone per FC-51, range 200 mm)                    │
 │                          battery voltage via 10-bit ADC (PowerModel)                             │
 │        │                                                                                        │
 │        ▼                                                                                        │
 │  RobotController.tick()  = port of loop():                                                      │
 │     radio/link failsafes → imuUpdate (complementary filter) → IR debounce, VBAT filter          │
 │     → OFF / STANDING_UP / ACTIVE / SITTING_DOWN / LOWBATT_LOCK                                  │
 │     → MANUAL heading hold  |  AUTO FORWARD / TURN / BACKUP  → heading PID (+ levelling PI)      │
 │     → GaitGenerator (tripod/ripple/wave) → IK (legIK port) → writeJoint clamp                   │
 │        │ joint targets (firmware degrees)                                                       │
 │        ▼                                                                                        │
 │  ServoBank: µs quantisation, calibration error (offset + gain), slew limit (0.13 s/60° @ 6 V)  │
 │        │ ctrl (rad)                                                                             │
 │        ▼                                                                                        │
 │  MuJoCo: position actuators (stall torque 1.08 N·m @ 6 V reached at 7° error, back-EMF          │
 │  damping, gearbox armature/friction), rubber-foot contacts → torques → currents → PowerModel   │
 └─────────────────────────────────────────────────────────────────────────────────────────────────┘
                │
                ▼
           Telemetry (per tick) → Log (numpy arrays, CSV)
```

### Python API
```python
import sys; sys.path.insert(0, r"path\to\TwinForge\digital_twin")
from hexapod_twin.config import RobotConfig
from hexapod_twin.simulation import HexapodSim, policies, turn_step
from hexapod_twin.controller import Command

cfg = RobotConfig.load()                          # configs/hexapod_default.json = the real robot
sim = HexapodSim(cfg, scenario="arena")           # 'flat' | 'arena' | 'terrain'
log = sim.run(60.0, policies.autonomous())        # arms, stands up, then AUTO mode
print(log.path_len[-1], log.manoeuvres[-1], log.events[:5])
log.to_csv("auto_run.csv")
tel = sim.step(Command(ly=100, pot1=255, pot2=128, armed=True, auto=False, link=True))   # one 20 ms tick
```

| Module | Main API | Notes |
|---|---|---|
| `config.py` | `RobotConfig.load(path)`, `.save()`, `.to_dict()`, `RobotConfig.from_dict()`, `.validate() -> [Issue(level, field, message)]`, `cfg.servo.stall_torque_nm(v)`, `cfg.servo.max_speed_rad_s(v)` | nested dataclasses; unknown JSON keys are ignored with a warning |
| `kinematics.py` | `leg_layout(cfg)`, `ik(cfg, leg, foot_mm) -> (deg, reachable)`, `fk()`, `neutral_foot()`, `workspace_side()` | firmware angle conventions; 2- and 3-DOF |
| `gait.py` | `GaitGenerator(cfg, legs).update(dt, vx, vy, wz, pose_blend, height, …) -> feet (n,3)` | identical to `gaitUpdate()` for the 6-leg tripod |
| `pid.py`, `imu.py`, `servo.py`, `power.py` | `PID`, `SimIMU`, `ServoBank`, `PowerModel` | see section 5 |
| `model_builder.py` | `build_mjcf(cfg, scenario, seed)`, `build_model(...) -> (MjModel, ModelInfo)` | cameras `track`, `closeup`, `side`, `top`, `overview`, `topdown` |
| `controller.py` | `Command`, `RobotController.tick()`, `.heading_pid_enabled`, `.leveling_enabled`, `.set_heading_gains()` | port of `loop()` |
| `simulation.py` | `HexapodSim`: `.reset()`, `.step()`, `.run()`, `.stand_up()`, `.push()`, `.set_pid_enabled()`, `.ir_rays()`, `.render()`, `.snapshot()/.restore()` | headless about 30-40x real time |
| `analysis.py` | `static_report(cfg)`, `calibration_run(cfg, seconds)`, `plot_workspace/top_view/leg_side` | used by the Studio report |
| `autotune.py` | `autotune_heading_pid(cfg, workers, max_evals, progress_cb)`, `plot_convergence()` | spawn-safe multiprocessing; scripts need an `if __name__ == "__main__"` guard |
| `firmware_export.py` | `export_config_h(cfg, out_path)`, `verify_compile(path)`; `python -m hexapod_twin.firmware_export --verify` | 6x3 only; refuses to write into `firmware/` |
| `sim_app.py` | `python -m hexapod_twin.sim_app` | live twin + Virtual Remote |
| `studio/` | `python -m hexapod_twin.studio.app` | configurator GUI (customtkinter) |

**Telemetry fields:**
- time and state: `t, state, mode, auto_state, link, armed, pid_enabled`;
- heading: `yaw_est, yaw_true, target, err, wz_cmd`;
- attitude: `roll/pitch_est, roll/pitch_true`;
- IR: `irL, irR` (debounced), `irL_raw, irR_raw, ir_dist_mm`;
- position: `x, y, z, heading_world, path_len`;
- power: `servo_current_a, battery_current_a, vbat, soc, buck_limited`;
- servos and joints: `max_util, joint_torques, joint_pos_deg, joint_target_deg,
  servo_currents`;
- contacts and behaviour: `foot_contacts, obstacle_contacts, body_obstacle_contacts,
  contact_episodes, manoeuvres`.

Controller events are `(sim_time, message)`.

**Geom groups:**
- 0 = world (the only group the IR rays can see);
- 1 = world decoration;
- 2 = robot visuals, including the servo boxes;
- 3 = robot collision proxies.

---

## 7. Project structure
```
digital_twin/
  TwinForge.bat             double-click: TwinForge (HexapodTwin.bat is a shim that calls it)
  run_studio.bat            double-click: TwinForge Studio
  run_*.bat                 classic-viewer launchers (same as TwinForge.bat --legacy)
  README.md                 this guide
  SPEC*.md                  build specifications (robot facts, API contracts, acceptance criteria)
  requirements.txt          Python dependencies (exact versions in requirements.lock.txt)
  configs/
    hexapod_default.json    Hexapod H1, the real robot (every firmware constant + sim parameters)
    hexapod_full_systems.json  H1 with the actuator, power and thermal models on
    hexapod_mk2_sensors.json   Hexapod Mk2 (virtual prototype): sensor suite + systems model
    quadruped_example.json  4 legs, wave gait
    octopod_example.json    8 legs, tripod gait
  hexapod_twin/             the Python package
    config.py kinematics.py gait.py pid.py imu.py servo.py power.py
    model_builder.py controller.py simulation.py analysis.py autotune.py
    sim_app.py              live twin: MuJoCo viewer + Virtual Remote & Telemetry
    firmware_export.py      RobotConfig -> firmware Config.h (6x3) + arduino-cli compile check
    studio/                 Studio GUI: app.py (entry), gui.py, hardware_tab.py, schema.py (fields),
                            report.py (checks), previews.py, jobs.py (background work), launch.py,
                            brand.py, widgets.py, theme.py, tour.py (self-tests)
    app/ render/ worlds/ input/ audio/     TwinForge app, renderer, worlds, gamepad, sound
    systems/ sensors/ hardware/            HIL models, sensor suite + Sensor Lab, hardware validator
    branding.py             product name, version and credit
  plugins/sensors/          example sensor plugin
  packaging/                PyInstaller spec, Inno Setup script, icon, build and install checks
  tests/                    acceptance tests (pytest), including tests/test_baseline.py
  scripts/generate_results.py   all figures, renders, videos and metrics
  results/                  generated figures and metrics (do not edit by hand)
  exports/                  Studio output: Config.h, MJCF, sim_app_last.log
  .venv/                    Python 3.11 with all dependencies (MuJoCo 4.0.1, …)
```

---

## 8. Tests and self-checks
```bat
cd TwinForge
digital_twin\.venv\Scripts\python.exe -m pytest digital_twin\tests -q -m "not slow"   &REM quick suite
digital_twin\.venv\Scripts\python.exe -m pytest digital_twin\tests -q -m slow         &REM 90 s AUTO run per world

cd digital_twin
.venv\Scripts\python.exe -m hexapod_twin.sim_app --mode auto --smoke 20           &REM live twin self-test
.venv\Scripts\python.exe -m hexapod_twin.studio.app --smoke --launch-smoke 6      &REM Studio self-test
TwinForge.bat --smoke 20 --world lab --mode auto                                  &REM app self-test
```

`tests/test_core.py` covers SPEC section 3:
- IK/FK round trip (2- and 3-DOF);
- MuJoCo vs analytic FK for 4/6/8 legs;
- stand-up;
- PID ON/OFF walk;
- autonomous ±60° turns;
- a 90 s arena run;
- quadruped and octopod walking;
- real-time factor;
- standing current.

It also has firmware-parity tests (PID, gait), IMU signs, IR self-occlusion for 4/6/8
legs, failsafes and an auto-tune smoke test.

**Screen-size testing:** set `HEXAPOD_SIMULATE_SCREEN=1366x768@1.25` (resolution @
Windows scaling) before starting either app. It then lays itself out as it would on that
screen, which lets you check projector layouts on a single screen.

---

## 9. Troubleshooting

| Symptom | Fix |
|---|---|
| `Python venv not found` | The `.venv` folder is missing or was moved to another PC. Recreate it (needs internet): `py -3.11 -m venv .venv` then `.venv\Scripts\pip install -r requirements.txt`. A venv is tied to the base Python it was created from, so recreate it on every new machine. |
| A window opens and closes immediately | Start the `.bat` from a `cmd` window to read the message. The launchers pause on errors. |
| Text too big or cut off, or the window is larger than the screen | Start the apps **after** connecting the projector (they fit themselves to the screen at start). Studio: `run_studio.bat --ui-scale 0.8`. |
| The twin opens on the laptop, not the projector | Press **Win+P → Duplicate**, or drag the windows (Win+Shift+←/→ moves a window between screens). |
| Keys do nothing in the twin | Click the **Virtual Remote** window once. It needs keyboard focus (the 3-D viewer does not take the remote's keys). |
| The robot does not move | Check that the ARM switch is on (automatic after 2 s; or press Enter). In MANUAL, hold **W**, and check the SPEED pot is above 0. Also check that the banner does not say `PAUSED` or `RADIO LOST`. |
| Motion stutters, or the HUD shows less than `1.00x real time` | Plug in the charger, close heavy programs, and wait for a Studio auto-tune to finish (it uses all CPU cores). |
| The 3-D viewer is black or does not open (OpenGL error) | Run on the laptop itself, not over Remote Desktop, and update the graphics driver. Fallback: `results\twin_autonomous.mp4`. |
| *▶ Simulate* in the Studio shows nothing | Read `%LOCALAPPDATA%\TwinForge\logs\` (or `exports\sim_app_last.log` for the classic viewer). The Studio also shows the last lines if the app fails to start. |
| `Export firmware Config.h` refuses | Only a 6-leg, 3-DOF robot can run on the real firmware. Other designs are simulation-only, so this is expected. |
| The compile check reports that arduino-cli was not found | `exports\Config.h` is still written; the compile check is optional. |
| Numbers in the app differ slightly from `results/` | Interactive runs follow different paths from the canonical scripted runs (wall-clock timing and your inputs). `results/` comes from deterministic headless runs. |

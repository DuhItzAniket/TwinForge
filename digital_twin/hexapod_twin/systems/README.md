# Engineering-physics layer (`hexapod_twin.systems`)

This layer adds actuators, the power system and whole-robot heating on top of the MuJoCo rigid-body
simulation. It works for any legged robot the platform can build: hexapod (as built), quadruped and
octopod presets. It answers questions such as:

- How much torque margin do these servos have?
- What does the battery deliver, and how far does it sag?
- Which part overheats first, and what happens to the robot when it does?

Every number here is a **typical datasheet value or a documented estimate**, not a measurement on the
robot's own parts. Each parameter carries a source note in the code (`sources=` in `actuator_db.py`,
docstrings in `power_system.py`, `thermal_db.py`).

## 1. Switching it on

The layer is **off by default**. With it off, `sim.systems is None` and the default robot is
bit-identical to the baseline (`tests/test_baseline.py`). To switch it on, add a `hardware` block to
the robot config:

```json
"hardware": {
  "systems": true,              // actuators + power + thermal models, telemetry and events
  "couple_physics": true,       // let the models change the physics (see section 5)
  "actuator": "MG995",          // any built-in id/alias, a catalogue part, or a dict (section 6)
  "pwm_hz": 50.0,               // PCA9685 frame rate (PWM servos only)
  "battery": {"cells": 3, "capacity_mah": 2200, "c_rating_cont": 80, "c_rating_burst": 160,
              "mass_g": 185, "r_wiring_mohm": 8.0},
  "regulator": "SZBK 20A",      // or "2x SZBK", "XL4016", "UBEC", "Castle BEC", "direct"
  "logic_regulator": "LM2596",
  "enclosure": "enclosed",      // "enclosed" | "vented" | "fan"
  "servo_wiring_mohm": 10.0,
  "time_scale_thermal": 1.0     // >1 = accelerated thermal time
}
```

`configs/hexapod_full_systems.json` is the real robot with everything on.

Python API (`sim = HexapodSim(cfg)`):

| Call | Returns |
|---|---|
| `sim.systems.snapshot()` | JSON-able dict: actuator summary, 18 per-joint records, power tree, thermal node list, events, cost per tick |
| `sim.systems.events` | `[(t, level, msg)]`, where level is INFO / WARN / CRITICAL / FAILED |
| `sim.systems.power.energy_balance()` | energy ledger in Wh plus its closing error |
| `sim.systems.thermal.summary()` | hottest node per group and the worst node |
| `robot_systems.actuator_trial(cfg, "DS3218")` | stand and walk this robot with another actuator; returns the key numbers |

The results section `scripts/generate_results.py --only systems` writes these figures:

- `fig_actuator_comparison.png`
- `fig_component_thermal.png`
- `fig_power_tree.png`

## 2. What is modelled

### 2.1 Actuators (`actuator_db.py`, `actuators.py`)

**Profiles.** Each actuator profile holds:

- stall torque and no-load speed at two or more voltages (the line between points is used);
- stall and idle current, dead band, PWM or bus frame, electronics latency;
- winding resistance, gear efficiency, mass and dimensions;
- a two-node thermal model (winding and case);
- burn-out temperature, and the firmware overheat shutdown temperature for smart servos.

`apply_profile` places the robot's 4.8 V and 6.0 V servo anchors so that torque and speed are **exact
at the supply voltage**. The MG995 at 6.0 V reproduces the original configuration exactly.

**Command latency.** A command is latched at the next frame boundary, which acts as a zero-order hold.
For PWM servos the frame is the PCA9685 frame (`pwm_hz`, 20 ms as built). Smart servos are not behind
the PCA9685, so they use their own bus period (about 1 ms, or `bus_frame_ms`). The latched command is
applied after the electronics latency. The mean latency is half a frame plus the electronics latency:

| Servo | Mean latency | On the 2 ms physics grid |
|---|---|---|
| MG995 at 50 Hz | 13 ms | 14 ms |
| XL430 | 1.3 ms | — |

A joint step test in the running simulation confirmed this. The command reached the servo after
14 ms instead of 2 ms with the ideal servo; with a PWM phase of 5, 15 or 19 ms it arrived after 8, 18
or 22 ms.

**Dead band.** A latched move smaller than half the dead band is ignored.

**Per-joint outputs.** Each joint reports:

- commanded and actual angle, and the error between them;
- torque, and torque as a % of the torque available;
- current, voltage, power and heat;
- winding temperature;
- saturation, latency, and whether the joint is enabled.

**Heat split.** Copper loss `(I - I_idle)^2 * R_w(T)` goes to the winding node. The rest of the
electrical power goes to the case node: driver losses, gear friction, and any mechanical work absorbed
when a joint is back-driven. Positive mechanical output goes into the legs.

### 2.2 Power system (`power_system.py`)

**Battery (LiPo).**

- Open-circuit voltage from `power.ocv_per_cell(SOC)`. Terminal voltage is solved exactly for the
  load power, and SOC is integrated from the current.
- Internal resistance from the C rating, using the heuristic `R_cell = (8.8 + 440/C) / Ah` mΩ. It is
  anchored on typical IR-meter readings: 2200 mAh 25C is 12 mΩ/cell, 80C is 6.5 mΩ/cell. Give
  `r_cell_mohm` to override it.
- Resistance against temperature: +2.5 %/K below 25 °C, and down to 0.7x when warm. A 3S 80C pack
  is 19.5 mΩ at 25 °C and 37 mΩ at -10 °C.
- Sag for a 3S 2200 80C pack (plus 8 mΩ of leads): 0.17 V at the 6 A walking draw, and about 1.2 V at
  44 A (20C).
- Warnings above the continuous and burst ratings, below the cutoff voltage, and at deep discharge.
- Without a `battery` entry, the pack keeps the original 35 mΩ (`PowerConfig.internal_resistance_ohm`).

**Regulators.**

- **SZBK 20 A:** the loss model is `thermal.buck_losses`, so it matches the buck-thermal slide; a test
  checks they agree to 1e-12.
- **XL4016, Hobbywing UBEC, Castle BEC, LM2596:** `P_loss = P_q + a I + b I^2`, fitted to the typical
  efficiency at half the rated current.
- **"direct":** no regulator; smart servos run from the pack.
- All regulators have a current limit (above it the output voltage collapses as `V_set * I_lim / I`)
  and a dropout of `0.6 V + 0.03 Ω * I`. They raise continuous-rating warnings, using the cooled rating
  when the fan is on.

**Rails.**

- One servo rail per regulator. `"2x SZBK"` splits it: the left legs on PCA9685 0x40 and the right
  legs on 0x41.
- Servo distribution wiring is 10 mΩ.
- The logic rail carries the MCU, radio, IMU and IR (`PowerConfig.logic_current_a`). It also carries
  the Mk2 sensor suite when one is configured: its 5 V current, converted through a 5 V switching
  stage (power conserving), or `logic_extra_ma` when you give it.

**Power tree and energy ledger.** Chemical energy = pack heat + wiring heat + regulator losses +
distribution loss + energy delivered to the servos and logic. The ledger closes to rounding (0.0 %).

### 2.3 Thermal network (`thermal.py`, `thermal_db.py`)

For the hexapod the network has 44 lumped nodes:

- 18 servo windings and 18 servo cases;
- one node per regulator, with the SZBK using BuckThermal's own R and C;
- the shell air, the battery, the MCU board, the logic regulator, the radio, the IMU, and the
  wiring/XT60.

Leg servos sit in the room air. Coxa servos release 50 % of their heat into the shell air. The
enclosure sets the shell-to-room conductance (`enclosed` / `vented` / `fan`).

**Integration.** Integration is exact for any time step (matrix exponential, cached per step size).
`time_scale_thermal` accelerates thermal time.

**Ambient temperature by world:**

| World | Ambient |
|---|---|
| lab | 26 °C |
| grassland | 30 °C |
| forest | 24 °C |
| mountain | 9 °C |
| beach | 32 °C |
| desert | 41 °C |
| mars | -20 °C |

On Mars every outside conductance is multiplied by 0.5, because the thin air convects about 10x worse
while radiation remains.

**Statuses.** Each node is OK, WARM, HOT, CRITICAL or FAILED, with limits per component type
(`thermal_db.STATUS_LIMITS`). FAILED latches until reset.

**Time constants (MG995, 2 W in one winding, free air):**

| Mode | Time constant | Notes |
|---|---|---|
| Winding fast mode | ~43 s | |
| Winding 63 % rise | ~4 min | |
| Case 63 % rise | ~8 min | |
| Slowest servo mode | ~13 min | |
| Whole robot (battery and shell) | ~40 min | |

**20-minute walk at 30 °C:**

| Enclosure | SZBK buck | Hottest winding |
|---|---|---|
| Closed shell | 95 °C | 102 °C |
| Fan + vents | 46 °C | 102 °C |

The hottest winding is the same with the fan because the leg servos are outside the shell.

## 3. Consequences (`couple_physics`)

With `couple_physics: false`, the models only observe. Failures produce "would ..." events and the
physics is untouched, apart from the command latency and the dead band, which are always on with
`systems`. With `couple_physics: true`:

| Cause | Effect on the robot |
|---|---|
| Rail voltage (sag, current limit, dropout) | torque limit (MuJoCo `forcerange`) and slew speed follow the actual servo voltage |
| Winding temperature | torque x `(1 - beta (T - 25)) / (1 + 0.00393 (T - 25))`, with beta 0.19 %/K for ferrite and 0.12 %/K for NdFeB |
| Winding FAILED | that joint goes limp (`sim.set_servo_enabled(i, False)`) |
| Servo regulator FAILED | its rail is lost (`sim.set_servo_power(False)`, or one side with split rails) |
| LiPo CRITICAL | event recommending to sit down |

The temperature derating means that at a 30 °C room, torque starts at about 97 % of the 25 °C
datasheet value.

**Reviewer check (accelerated time):**

- Walking in the closed shell at 120x, the SZBK failed after about 50 thermal minutes. The servo rail
  was cut and the body dropped from 107 mm to 23 mm: the robot collapses.
- With the fan, the buck stayed at 46 °C and the robot kept walking.
- In the desert at 60x, the closed-shell buck failed at about 30 thermal minutes. With the fan the robot
  survived, but sagged by about 10 mm as the windings reached 115 °C.

## 4. Cost

| Measure | Result | Budget |
|---|---|---|
| Systems model cost | 0.15–0.24 ms per control tick | ≤ 0.4 ms |
| Headless RTF (systems on) | 16–33x | ≥ 10x |
| Headless RTF (systems + the 16-sensor Mk2 suite) | 16–19x | |

## 5. Adding hardware

**A new actuator.** Add an `ActuatorProfile(...)` with `_add(...)` in `actuator_db.py`. At minimum
give `id`, `name`, `type`, `v_min`/`v_max`/`v_rated`, and torque and speed tables (`[[V, kg*cm], ...]`,
`[[V, s/60deg], ...]`). Also give stall current with its reference voltage, idle current, dead band,
frame, electronics latency, winding resistance, mass, dimensions and the thermal parameters, plus
`sources=[...]` stating what is datasheet and what is estimated. Without code changes you can also:

- use a part from `hardware/catalog.json` by its id;
- pass `"actuator": {"stall_torque_nm": 1.5, "v": 6.0, "speed_s60": 0.15, "stall_current_a": 3.0}`
  (a custom profile; unspecified fields are MG995-like);
- pass `{"base": "MG995", "idle_current_a": 0.2}` to start from a built-in and override fields;
- call `custom_profile(**numbers)`.

Then check that `actuator_trial(cfg, "<id>")` runs and that its numbers are plausible.

**A new battery.** Use a `battery` dict in `hardware` (`cells`, `capacity_mah`, `c_rating_cont`,
`c_rating_burst`, `mass_g`, and optionally `r_cell_mohm`, `r_wiring_mohm`, `initial_soc`). You can
also name a catalogue part (`"battery": "<catalog id>"`) or use a string such as `"4S 5000 50C"`.

**A new regulator.** Add an entry to `REGULATORS` in `power_system.py`:

- `kind`: `"efficiency"` for a generic loss fit, or `"szbk"` for the full buck model;
- `units` (2 = split per side), the input voltage range, `continuous_a`, `continuous_a_cooled`,
  `peak_a` (the current limit), `efficiency_typ` and `p_q_w`;
- `thermal={"model": ..., "r_scale": ...}` (r_scale = how much hotter than the SZBK per watt);
- `aliases` and a `source`.

Catalogue regulators are picked up automatically.

**A new robot.** Nothing is hexapod-specific. Joints, rails and thermal nodes are built from
`num_legs` and `dof_per_leg`; the quadruped (32 nodes) and octopod (56 nodes) presets run unchanged.

## 6. Limitations (read before quoting numbers)

**Actuator data**

- Datasheet values are typical. Hobby-servo listings vary: some MG995 listings give 8.5/10 kg*cm
  and 0.20/0.16 s at 4.8/6 V instead of the 9.4/11 and 0.17/0.13 used here (kept identical to the
  twin's original servo config). Stall currents for the DS3218 and DS3225 are user measurements
  (makers do not publish them). Servo thermal R and C are estimated from mass and area (±40 %).
- The servo current model is the twin's linear `idle + |tau|/tau_stall * (I_stall - idle)`. It does
  not include back-EMF (speed) or voltage dependence, so the walking current is torque-driven.
  Absolute heat values can be off by ±30 %.
- Backlash and the mechanical time constant are reported but not simulated beyond MuJoCo's armature
  and damping.

**Latency**

- The latency line runs on the 2 ms physics grid, so latency rounds up by up to 2 ms.
- `pwm_phase_ms = 0` (frame boundary exactly at the command tick) is the worst case, not the best: the
  boundary is processed before the new command, so latency = frame + electronics (23 ms). The default
  phase of half a frame gives the mean.

**Thermal**

- With `time_scale_thermal` above about 10x, the winding nodes (43 s fast mode) follow the gait-phase
  power ripple. Winding temperatures then swing ±3–5 K tick to tick. The average is correct; the
  peaks are exaggerated.
- With the latch on, a FAILED servo's heat is zeroed in the thermal network even when
  `couple_physics` is off (the joint still draws current in the power model). This only affects
  fault-case consistency.
- Mars: ambient -20 °C (the standalone `ThermalNetwork` default from `thermal_db` is -40 °C). Its
  convection factor is a single scalar (0.5).

**Power**

- The battery C-rating resistance is a heuristic. Real packs of the same label vary by 2x; measure
  the IR and pass `r_cell_mohm` for real numbers.
- The regulator is evaluated with the previous tick's pack voltage (one-tick lag; energy still closes).
- The Mk2 sensor current goes onto the logic rail through an assumed 5 V switching stage. Its base
  0.25 A already includes the radio and IR, so those are counted twice when the Mk2 suite lists them
  again (about 0.27 A at 5 V).
- `couple_physics` failures are irreversible until `sim.reset()`.

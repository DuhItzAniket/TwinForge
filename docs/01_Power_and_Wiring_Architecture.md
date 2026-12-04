# Hexapod: Power Distribution & System Architecture

## 1. Should the servos run at 5 V? (Short answer: run them at 6.0 V)

People often assume that a lower voltage means a lower current. For a servo under load, that's **wrong**:

- A servo's current is set mainly by the **torque it has to produce**: holding the body up, fighting gravity. The leg weight doesn't change with voltage, so the current needed to hold it barely changes either.
- At 5 V the MG995 has **less torque** (about 9.4 kg·cm vs about 11 kg·cm at 6 V). Under the same load it works closer to stall, gets hotter, and can stall more often, and a stall is when current is **highest** (about 2–2.5 A per servo).
- Only the *no-load* and *stall* currents drop at 5 V. The current under a typical walking load is about the same.

Torque check for this robot: **2.75 kg** total, tripod gait (3 legs carry the weight), so each leg carries F = 2.75 × 9.81 / 3 ≈ 9.0 N.
The femur servo's torque is F × *reach* (the horizontal distance from the femur joint to the foot):

| Stance reach | Femur torque | % of stall @5 V (9.4 kg·cm) | % of stall @6 V (11 kg·cm) |
|---|---|---|---|
| 100 mm (wide, "spider" stance) | 9.2 kg·cm | **98 %, basically stalled** | 83 % |
| **60 mm (used in firmware)** | **5.5 kg·cm** | 59 % | **50 %** |

Two decisions come out of this:
1. **Servo rail = 6.0 V.** At 5 V this robot would barely be able to stand.
2. **Narrow stance: feet 60 mm out from the femur joint** (`STAND_REACH` in `Config.h`). Don't widen it much. Cheap MG995 clones often give less torque than the datasheet says.

**Servo rail voltage: 6.0 V.** The MG995 is rated 4.8–7.2 V. 6.0 V leaves margin below the maximum, and the voltage will still sag to about 5.6–5.8 V under load.

## 2. Architecture overview

```
                    ┌──────────────────────────────────────────────────────────────┐
 3S LiPo 2200mAh    │                        HEXAPOD                               │
 11.1V (12.6V full) │                                                              │
   ║ XT60           │                                                              │
   ║                │                                                              │
 [15A blade fuse]   │                                                              │
   ║                │                                                              │
 [Main switch ≥20A] │                                                              │
   ║                │                                                              │
   ╠═══14AWG══► SZBK 20A buck (CV = 6.0 V, CC = ~15 A)                             │
   ║                 ║ 6.0 V servo rail (14AWG)                                    │
   ║                 ▼                                                             │
   ║            ┌─ STAR POINT (terminal block / bus bar) ─┐                        │
   ║            ║ 16AWG                       16AWG        ║                        │
   ║            ▼                                          ▼                        │
   ║     PCA9685 #1 (0x40) V+              PCA9685 #2 (0x41) V+                    │
   ║     + 2200µF cap                      + 2200µF cap                            │
   ║     LEFT legs: LF, LM, LR             RIGHT legs: RF, RM, RR                  │
   ║     9 servos (ch 0–8)                 9 servos (ch 0–8)                       │
   ║                                                                               │
   ╚═══22AWG══►[1A fuse]► LM2596 / MP1584 buck (7.5 V) ──► Mega VIN               │
                                                    Mega 5V ─► PCA VCC (logic) ×2   │
                                                           ─► MPU6050 VCC           │
                                                           ─► NRF24 adapter (5V→3.3V)│
                                                           ─► IR sensors VCC        │
                                                                                    │
   Battery sense: LiPo+ ─[20k]─┬─[10k]─ GND   (tap → Mega A0)                       │
                                                                                    │
   ALL GROUNDS JOINED: LiPo −, servo buck −, logic buck −, Mega GND, PCA GND        │
                    └──────────────────────────────────────────────────────────────┘
```

### Why it's built this way
| Design choice | Reason |
|---|---|
| Separate **servo rail** and **logic rail** | Servo current spikes cause voltage dips. If the Mega shares that rail it brown-outs and resets, and the NRF drops packets. |
| **Two PCA9685s**, one per side | Each board carries only about half the current (9 servos). The wiring follows the body's symmetry, and IK indexing stays simple. |
| **Star-point** distribution | Each PCA gets its own thick wire from the buck. Servo current for one side never passes through the other board's traces. |
| **2200 µF cap** on each PCA V+ | Absorbs the short current spikes when many servos start moving at once. It reduces voltage dips and jitter. |
| **CC limit** on the SZBK | If something jams or shorts, the buck limits current instead of burning wires or servos. |
| **15 A fuse** on the battery | The 80C LiPo can deliver more than 150 A into a short, so this is the last line of defence. |
| Mega fed at **7.5 V via VIN** | The Mega's onboard regulator would dissipate about 2 W at 12.6 V and overheat. At 7.5 V it's about 0.6 W. |
| **NRF24 adapter board** (5 V → 3.3 V) | The PA+LNA module draws up to about 120 mA peak. The Mega's 3.3 V pin only gives about 50 mA. |
| Battery voltage divider | Software low-voltage cutoff at 10.5 V (3.5 V/cell) protects the LiPo. |

> **Chosen parts:** logic buck = **LM2596** (set to 7.5 V); IMU = **MPU6050** (the MPU9250's magnetometer is unreliable next to servo and battery currents, and the gyro yaw with bias calibration is enough for heading PID); IR = **FC-51-style digital modules** (adjust the blue pot for about 15–20 cm detection).

> **If the LM2596 fails:** Temporary option: LiPo → Mega VIN directly (12.6 V is in range), and power the NRF adapter from the **6 V servo rail** (its AMS1117 accepts that), plus a 100 µF cap on the adapter. That keeps the Mega regulator's load low enough. Buy an LM2596 (very cheap) when you can.

### ⚠️ Rules that prevent burning things
1. **Never** connect PCA9685 **V+** (servo power) to the Mega's 5 V. The PCA's **VCC** pin (logic) goes to the Mega's 5 V. **V+** goes to the 6 V servo rail only.
2. **Set the SZBK to 6.0 V with nothing connected** and measure with a multimeter. A new one may be set to anything, up to 36 V.
3. **Common ground** everywhere. Without it, the PWM signals have no reference and servos twitch randomly.
4. When uploading over USB, the servo rail can stay off. The PCAs' logic runs from the Mega's 5 V.
5. Do the first power-up with the **robot on a box, legs hanging free**.
6. Keep the LiPo above 3.5 V/cell (10.5 V total). Never discharge below 3.3 V/cell.

## 3. Current & battery budget (estimates)

| State | Servo-rail current @6 V | Battery current @11.1 V (η≈90 %) |
|---|---|---|
| Idle (powered, unloaded) | 0.2–0.5 A | ~0.3 A |
| Standing (2.75 kg) | 4–7 A | 2.5–4 A |
| Walking (tripod, 2.75 kg) | 7–12 A avg, 15–18 A peaks | 5–7 A avg |
| All 18 stalled (fault) | 40 A+ | limited by CC on the buck |

Runtime ≈ 2.2 Ah × 0.8 usable / ~6 A ≈ **15–20 min of walking**. That's enough for a test session. Charge between tests.

Buck rating: the SZBK is rated 20 A, but in practice it handles about 12–15 A continuous without a fan. Point a small 5 V fan at it, or mount it where it gets airflow.

## 4. Wire gauges
| Run | Gauge |
|---|---|
| LiPo → fuse → switch → SZBK input | 14 AWG silicone |
| SZBK output → star point | 14 AWG |
| Star point → each PCA V+ | 16 AWG, as short as possible |
| Logic (VIN, sensors, I²C, SPI) | 22–26 AWG / jumper wires |
| Servo extension leads | stock (keep short; twist signal/GND) |

## 5. Pin map: Hexapod (Arduino Mega 2560)

| Function | Mega pin | Notes |
|---|---|---|
| I²C SDA (PCA #1, PCA #2, MPU6050) | 20 | shared bus |
| I²C SCL | 21 | shared bus |
| PCA OE (both boards, tied) | 8 | active LOW, used as emergency stop / staggered start |
| NRF24 MOSI / MISO / SCK | 51 / 50 / 52 | hardware SPI |
| NRF24 CE | 49 | |
| NRF24 CSN | 53 | |
| IR sensor Left (FC-51, OUT) | 22 | digital, LOW = obstacle; VCC 5V |
| IR sensor Right (FC-51, OUT) | 23 | digital, LOW = obstacle |
| Battery sense | A0 | 20k/10k divider, ÷3 |
| Status LED | 13 | onboard |

**I²C addresses:** PCA #1 = 0x40 (default). PCA #2 = **0x41**: solder the **A0** jumper pad on the second board. MPU6050 = 0x68.

### Servo channel map
| Leg | Coxa | Femur | Tibia | Board |
|---|---|---|---|---|
| LF | 0 | 1 | 2 | PCA #1 (0x40) |
| LM | 3 | 4 | 5 | PCA #1 |
| LR | 6 | 7 | 8 | PCA #1 |
| RF | 0 | 1 | 2 | PCA #2 (0x41) |
| RM | 3 | 4 | 5 | PCA #2 |
| RR | 6 | 7 | 8 | PCA #2 |

Software servo index 0–17 = LF_C, LF_F, LF_T, LM_C … RR_T (left side first).

## 6. Pin map: Remote controller (Arduino Uno)

| Function | Uno pin |
|---|---|
| Joystick 1 X / Y | A0 / A1 |
| Joystick 2 X / Y | A2 / A3 |
| Pot 1 / Pot 2 | A4 / A5 |
| Joystick 1 switch / Joystick 2 switch | D2 / D3 (INPUT_PULLUP) |
| Toggle 1: **MANUAL / AUTO** | D4 (INPUT_PULLUP) |
| Toggle 2: **ARM / DISARM** (servos enable) | D5 (INPUT_PULLUP) |
| Red LED | D6 (via 220 Ω) |
| Buzzer | D7 |
| NRF24 CE / CSN | D9 / D10 |
| NRF24 MOSI / MISO / SCK | D11 / D12 / D13 |

Power: 2× 18650 in series (7.4–8.4 V) → switch → Uno VIN. NRF24 via a 5 V→3.3 V adapter board from the Uno's 5 V pin, plus a 10–100 µF cap.

## 7. Control system architecture

```
            ┌────────── REMOTE (Uno) ──────────┐
            │ joysticks, pots, MODE, ARM       │
            └───────────────┬──────────────────┘
                            │ NRF24 @ 50 Hz  (packet + timeout failsafe)
                            ▼
 ┌──────────────────────── HEXAPOD (Mega) ───────────────────────────────┐
 │                                                                       │
 │  MODE = MANUAL:  joystick → (vx, vy, yaw_rate) ─────────────┐         │
 │                                                             │         │
 │  MODE = AUTO:    IR L/R → behaviour state machine           │         │
 │                  (FORWARD / TURN_LEFT / TURN_RIGHT / BACKUP)│         │
 │                  → target heading ψ_ref                     │         │
 │                                                             ▼         │
 │  MPU6050 ─► complementary filter ─► ψ, roll, pitch ─► PID controllers  │
 │                                       • Heading PID:  ψ_ref − ψ → yaw  │
 │                                       • Level PID: roll/pitch → body   │
 │                                         tilt compensation (optional)   │
 │                                                             │         │
 │                                                             ▼         │
 │                       Gait generator (tripod) → foot positions        │
 │                                                             │         │
 │                       Inverse kinematics (per leg) → joint angles      │
 │                                                             │         │
 │                       Calibration (offset, direction, µs/°) → µs       │
 │                                                             │         │
 │                       PCA9685 ×2 → 18 × MG995                          │
 └───────────────────────────────────────────────────────────────────────┘
```

- **Manual mode:** the joysticks drive velocity. The heading PID still runs, so the robot walks straight when you aren't steering. That's a good before/after comparison for the report.
- **Auto mode:** the IR sensors trigger turns of a set angle, for example ±60°. The heading PID holds and ends each turn using the IMU yaw.
- **Failsafe:** if no radio packet arrives for 500 ms, the robot stops and stands still.
- **Low battery:** below 10.5 V, the robot sits down, disables the servos (OE HIGH), and the remote beeps.

## 8. First power-up checklist
1. ☐ SZBK set to **6.0 V** with no load (multimeter). Set CC to about 15 A, or leave it at maximum if you can't set it without a load.
2. ☐ Logic buck set to **7.5 V** with no load.
3. ☐ Continuity check: no short between servo rail + and GND, or between battery + and GND.
4. ☐ PCA #2 A0 pad soldered. Run an I²C scanner: it should show 0x40, 0x41, 0x68.
5. ☐ Robot on a box, legs free. Connect **one servo**, run the calibration sketch, and check that it moves.
6. ☐ Then connect all 18. The calibration sketch powers them up **one by one** (staggered) to avoid inrush.
7. ☐ Measure the servo rail while all servos hold position. It should stay above 5.5 V.

# Servo Calibration Procedure

Sketch: `firmware/ServoCalibration/ServoCalibration.ino` (Serial Monitor at 115200 baud, line ending "Newline").
Library: *Adafruit PWM Servo Driver Library*.

## Reference ("zero") pose
Every joint's **neutral** is the pulse width that puts the joint at this pose:

| Joint | Reference position |
|---|---|
| Coxa | Leg points straight out, at 90° to the body edge it's mounted on |
| Femur | Horizontal (parallel to the ground) |
| Tibia | Vertical: 90° to the femur, foot pointing straight down |

This pose matches the IK's zero angles, so the main firmware needs no extra offsets.

## Steps
1. **Mechanical pre-alignment** (horns OFF):
   - Power the servo rail and send `a`. All servos go to 1500 µs, one by one.
   - With each servo held at 1500 µs, fit the horn/link as close to the reference pose as the spline allows. One MG995 spline tooth is about 14.4°, so you'll be within ±7°.
2. **Software trim**: select each servo with `n` / `b` or `#index`. Nudge it with `w`/`s` (±10 µs) and `e`/`d` (±1 µs) until the joint is exactly in the reference pose. Use a small set square or protractor.
3. **Direction**: from neutral, send `e` a few times (pulse increases) and watch which way the joint moves. The convention is:
   - Coxa: + moves the leg **forward**
   - Femur: + moves the leg **up**
   - Tibia: + moves the foot **outward**

   If it moves the other way, press `r` to flip `dir`. Left and right sides are mirrored, so about half the servos will be −1.
4. **µs per degree** (do it once on 2–3 servos and average): press `t`, measure the angle moved (A°), then `us_per_deg = 500 / A`. The MG995 is typically about 10–11 µs/°.
5. Press `p` and copy the printed `NEUTRAL_US[]` and `DIR_SIGN[]` arrays (plus your µs/° value) into the main firmware. **Save them in a text file too.** The values are lost when the Mega resets.

## Tips
- `k` makes every servo limp immediately. Use it if anything binds or buzzes.
- A servo that **buzzes continuously** at neutral is pushing against a mechanical stop. Re-seat its horn.
- If all pulses look slightly off (check with an oscilloscope or by measuring the angle), adjust `setOscillatorFrequency()` between about 25–27 MHz.
- Record a photo of the robot in the reference pose for your report.

# Firmware Bring-up & PID Tuning

| Sketch | Board | Purpose |
|---|---|---|
| `firmware/ServoCalibration` | Mega | Find neutral and direction for each of the 18 servos |
| `firmware/HexapodMain` | Mega | Full robot: radio, modes, PID, gait, IK |
| `firmware/RemoteController` | Uno | Joysticks, switches and feedback |

Libraries (already installed): **RF24** (TMRh20), **Adafruit PWM Servo Driver Library**. The MPU6050 is read directly over I²C, so it needs no library.
Everything you tune is in `firmware/HexapodMain/Config.h`.

## Bring-up order (do NOT skip steps)
1. **Calibrate** with `ServoCalibration` (see doc 02). Paste `NEUTRAL_US`, `DIR_SIGN` and `US_PER_DEG` into `Config.h`.
2. **Check the mount angles:** with all servos at neutral, check the direction each coxa points. `LEG_MOUNT_DEG` assumes 45° / 90° / 135° (corner / middle / corner). Measure yours and fix it if it's different.
3. **IMU axes:** flash `HexapodMain` with the servos unpowered and open the Serial Monitor at 115200 baud. Tilt the nose up: `pitch` should go **+**. Lift the left side: `roll` **+**. Rotate left (CCW from above): `yaw` **+**. Flip `IMU_*_SIGN` for any axis that's wrong.
4. **Radio:** flash `RemoteController`. On the remote's Serial Monitor, `link=1` and a sensible `vbat=` mean both directions work. A fast-blinking LED means no link. Check the NRF adapter power and the 10–100 µF capacitor.
5. **IR:** hold a hand about 15 cm in front of each sensor. The module's LED lights and `irL`/`irR` = 1 in the log. Adjust the blue potentiometer on the module to set the detection distance.
6. **First stand:** robot on a box, ARM switch on. The robot powers up servo by servo into the sit pose, then rises over 2 s. Check that no joint hits a limit or buzzes.
7. **On the floor:** start in MANUAL with pot1 (speed) at minimum. Walk forward, strafe and turn.
8. **AUTO:** toggle 1 → AUTO. The robot walks forward and turns away from obstacles.

## Control system summary (for the report)
- **Sensor fusion:** a complementary filter (α = 0.98) combines the gyro's short-term accuracy with the accelerometer's long-term reference for roll and pitch. Yaw is the integrated gyro Z rate, with the bias measured at startup (500 samples) and a 0.3 °/s deadband to limit drift.
- **Heading PID:** `ω_cmd = Kp·e + Ki∫e dt − Kd·dψ/dt`, with `e = ψ_ref − ψ`.
  - The derivative acts on the measurement, so there's no derivative kick when the target heading jumps by 60°.
  - The integral is clamped (anti-windup), and the output is limited to ±20 °/s.
- **Manual mode:** while the pilot isn't turning, the PID holds the heading captured when the stick was released, so the robot walks straight.
- **Autonomous mode:** a state machine with three states.
  - **FORWARD:** walks forward. If the left IR fires, the target becomes ψ − 60° (turn right). If the right IR fires, ψ + 60° (turn left). If both fire, it goes to BACKUP.
  - **BACKUP:** walks backwards for 1.5 s, then the target becomes ψ − 90°.
  - **TURN:** finishes when |e| < 5° for 300 ms.
- **Gait:** an alternating tripod (A = LF+LR+RM, B = LM+RF+RR). Each leg's stride is (v + ω × p)·T/2. All strides are scaled together so none exceeds 50 mm. Swing height follows a sine profile.
- **IK:** the closed-form 3-DOF solution (law of cosines) is verified against forward kinematics. The femur and tibia angles are referenced to "femur horizontal, tibia vertical".
- **Optional levelling PID:** a PI controller on roll and pitch changes each foot's height (`ENABLE_LEVELING`).
- **Safety:**
  - Servos power up one at a time.
  - If the radio link drops for 0.5 s, the robot stops and keeps standing. After 5 s without a link it sits down.
  - Below 10.5 V for 3 s, the robot sits, turns the servos off and stays locked.
  - The remote won't arm if its ARM switch was already on at power-up.

## Heading PID tuning procedure
Use MANUAL mode. Walk forward with no stick input and watch `yaw`, `target` and `err` in the log.
1. Set `HDG_KI = 0`, `HDG_KD = 0`. Raise `HDG_KP` from 0.5 until the robot corrects drift quickly but starts to wiggle side to side. Then back off about 30%.
2. Add `HDG_KI` (0.05 → 0.3) until a steady offset (a constant `err`) disappears. That offset comes from uneven legs or a slipping foot.
3. Add a little `HDG_KD` (0.02–0.1) only if the turns in AUTO overshoot.
4. Test turns in AUTO: put an obstacle on one side and check that the turn ends within about ±5° of 60°.

## Getting plots for the report
The Mega prints CSV lines starting with `LOG,` at 10 Hz:
`t_ms,state,mode,auto,yaw,target,err,wz_cmd,roll,pitch,irL,irR,vbat,link`

1. Copy the Serial Monitor output, or use a serial logger such as PuTTY's logging, into a `.csv` file.
2. Plot `yaw` and `target` against time. A good comparison: walk 2 m with the PID off (`HDG_KP = HDG_KI = 0`) and then with it on. The final heading error and drift show the PID's effect.
3. Plot `err` during an autonomous 60° turn. It shows rise time, overshoot and settling time.

Send me the CSV and I'll make the plots for you.

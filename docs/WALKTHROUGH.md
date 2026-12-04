# TwinForge walkthrough

A ten-minute guided tour of TwinForge. It covers the robot, its control system, the engineering
physics and the hardware tools. Everything shown is simulated.

> **Before you start:** plug in the charger, connect the gamepad receiver **before** launching
> TwinForge, and check the pad under **Controller Setup**. Close heavy applications for the smoothest
> frame rate.

## 1. Choose a robot (Robot Library)

Launch **TwinForge** from the desktop shortcut, then open **Change** next to the active project.

- **Hexapod H1:** the physically built robot, with 18 × MG995 servos, an Arduino Mega 2560, an MPU6050
  IMU and two IR sensors.
- **Hexapod Mk2:** a virtual prototype that carries a full simulated sensor payload.
- **Quadruped / Octopod:** different robots built from the same code.

## 2. Autonomous obstacle avoidance (Robotics Lab Arena)

Select **Robotics Lab Arena**, set the mode to **Autonomous** and press **SIMULATE**.

1. The robot boots with its servos limp, calibrates the gyro bias, then powers the servos up one by
   one and stands.
2. It walks forward at 60 mm/s. When an IR sensor fires, the heading PID turns it 60° away from the
   obstacle. When both fire, it backs up and turns 90°.
3. Watch the **heading dial**: the target heading jumps, and the error settles within a few degrees.

## 3. Drive it yourself (any outdoor world)

Press **START → Change world**, pick **Meadow** or **Pine & Oak Forest**, and switch to **Manual**
with **X**.

- Left stick walks and strafes, right stick turns, **A** stands the robot up or sits it down.
- The D-pad changes body height and speed. **RT** gives a turbo boost and **LT** gives precise control.
- Footstep sounds follow the surface under each foot: grass, leaves, rock, sand.

## 4. Why the heading PID matters

Walk straight ahead and press **LB** to turn the heading PID off. Small servo offsets and gain
differences make the robot drift. Press **LB** again and it locks back onto its heading. In the
results, heading error falls from 18.9° to 0.07° over a 20 s walk.

## 5. Systems page and the failure scenario

Press **BACK** (or Tab) to open the **Systems** page:

- **Power tree:** battery → SZBK buck → servo rail → 18 servos, with live volts, amps, efficiency and
  losses.
- **Actuator table:** torque used, current, winding temperature and latency for every joint.
- **Thermal list:** every component against its limit, including the air inside the shell.

Then open **START → Failure scenario**. In accelerated time the buck converter overheats inside the
sealed shell and the servo rail is lost, as happened to the real robot. Choose **Re-run with vents +
30 mm fan** and the same session stays at a safe temperature.

## 6. Sensor Lab (Hexapod Mk2)

From the main menu open **Sensor Lab**. A ground-station dashboard shows thermal, RGB and depth
cameras, a 2D LiDAR, GPS, compass, barometer, foot forces, servo feedback, a power monitor, the
radio link and a plugin gas sensor, all updating live as you drive.

## 7. Validate hardware before buying it (TwinForge Studio)

Open **Studio → Hardware & Sensors**.

- Swap MG995 servos for DS3218, add a second buck converter, or change the battery. The validation
  report updates immediately.
- On the Mk2 sensor set it finds real integration problems. For example, an **INA219 at I²C address
  0x40 collides with the PCA9685 servo driver at 0x40**, and the fix is to strap the INA219 to 0x44.
- Export the bill of materials, or launch the configured robot straight into the simulator.

## 8. Where it goes next

Wheeled rovers, manipulator arms and drones are on the roadmap, along with hardware-in-the-loop
telemetry from the physical robot.

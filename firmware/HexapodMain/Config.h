// ================== HEXAPOD CONFIGURATION ==================
// Everything you may need to tune lives in this file.
#pragma once
#include <Arduino.h>

// ---------------- Pins (Arduino Mega) ----------------
#define PIN_OE        8     // OE of both PCA9685 (active LOW)
#define PIN_NRF_CE    49
#define PIN_NRF_CSN   53
#define PIN_IR_LEFT   22    // FC-51 style module, OUT pin
#define PIN_IR_RIGHT  23
#define IR_ACTIVE     LOW   // FC-51 outputs LOW when it sees an obstacle
#define PIN_VBAT      A0    // LiPo+ -[20k]-+-[10k]- GND
#define PIN_LED       13

// ---------------- Geometry (mm) ----------------
// Body frame: X = forward, Y = left, Z = up. Origin = body centre.
const float L_COXA  = 56.752f;
const float L_FEMUR = 87.632f;
const float L_TIBIA = 163.691f;

// Leg order: 0 LF, 1 LM, 2 LR, 3 RF, 4 RM, 5 RR  (= servo index / 3)
const float LEG_X[6] = { 100.94f,   0.000f, -100.94f,  100.94f,    0.000f, -100.94f };
const float LEG_Y[6] = {  57.112f, 105.722f,  57.112f, -57.112f, -105.722f, -57.112f };
// Direction the coxa points when it is at its calibrated neutral,
// in degrees CCW from +X (forward), seen from above.  >>> VERIFY ON YOUR ROBOT <<<
const float LEG_MOUNT_DEG[6] = { 45.0f, 90.0f, 135.0f, -45.0f, -90.0f, -135.0f };

// ---------------- Poses ----------------
// "reach"  = horizontal distance femur joint -> foot. Small reach = less femur torque.
// "height" = how far the foot is below the coxa joint.
const float STAND_REACH  = 60.0f;
const float STAND_HEIGHT = 110.0f;
const float SIT_REACH    = 130.0f;
const float SIT_HEIGHT   = 60.0f;
const float HEIGHT_MIN   = 90.0f;    // pot2 range for body height
const float HEIGHT_MAX   = 130.0f;
const float POSE_TIME_S  = 2.0f;     // sit <-> stand transition time

// ---------------- Gait (tripod) ----------------
const float GAIT_PERIOD_S = 1.2f;    // one full cycle (both tripods step once)
const float STEP_HEIGHT   = 35.0f;   // foot lift (mm)
const float MAX_STRIDE    = 50.0f;   // max foot travel per half-cycle (mm)
const float VMAX_MM_S     = 2.0f * MAX_STRIDE / GAIT_PERIOD_S;   // ~83 mm/s
const float WZ_MAX_DPS    = 20.0f;   // max turn rate (deg/s)
const float CMD_SMOOTH_S  = 0.30f;   // low-pass on velocity commands

// ---------------- Servo calibration ----------------
// Paste the arrays printed by ServoCalibration ('p' command) here.
// Order: LF_C, LF_F, LF_T, LM_C, LM_F, LM_T, LR_C, LR_F, LR_T,
//        RF_C, RF_F, RF_T, RM_C, RM_F, RM_T, RR_C, RR_F, RR_T
const int NEUTRAL_US[18] = {
  1500, 1500, 1500,
  1500, 1500, 1500,
  1500, 1500, 1500,
  1500, 1500, 1500,
  1500, 1500, 1500,
  1500, 1500, 1500
};
const int8_t DIR_SIGN[18] = {
  1, 1, 1,
  1, 1, 1,
  1, 1, 1,
  1, 1, 1,
  1, 1, 1,
  1, 1, 1
};
const float US_PER_DEG = 10.5f;      // measure with the 't' command

// Joint limits in degrees (relative to reference pose). Coxa, Femur, Tibia.
const float JOINT_MIN[3] = { -50.0f, -60.0f, -80.0f };
const float JOINT_MAX[3] = {  50.0f,  85.0f,  50.0f };

// ---------------- IMU (MPU6050) ----------------
// Mount the chip with X forward, Y left, Z up. If mounted differently,
// flip these signs until: nose-up -> pitch +, left side up -> roll +, turn left -> yaw +.
const float IMU_ROLL_SIGN  = 1.0f;
const float IMU_PITCH_SIGN = 1.0f;
const float IMU_YAW_SIGN   = 1.0f;
const float COMP_ALPHA     = 0.98f;  // complementary filter (gyro weight)

// ---------------- PID gains ----------------
// Heading PID: error in deg -> turn rate in deg/s
const float HDG_KP = 1.2f, HDG_KI = 0.15f, HDG_KD = 0.05f;
const float HDG_I_MAX = 8.0f;        // deg/s of integral authority
// Body-levelling PID (optional): error in deg -> body correction in deg
const bool  ENABLE_LEVELING = false;
const float LVL_KP = 0.0f, LVL_KI = 1.5f, LVL_KD = 0.0f;
const float LVL_MAX_DEG = 10.0f;

// ---------------- Autonomous behaviour ----------------
const float    AUTO_SPEED_MM_S  = 60.0f;
const float    TURN_ANGLE_DEG   = 60.0f;   // turn away from a one-sided obstacle
const float    BACKUP_TURN_DEG  = 90.0f;   // turn after backing up (both sensors)
const uint32_t BACKUP_MS        = 1500;
const float    TURN_TOL_DEG     = 5.0f;
const uint32_t TURN_SETTLE_MS   = 300;
const uint32_t TURN_TIMEOUT_MS  = 8000;
const uint8_t  IR_DEBOUNCE      = 3;       // consecutive 20 ms reads

// ---------------- Safety ----------------
const uint32_t RADIO_TIMEOUT_MS = 500;     // stop if no packet for this long
const float    VBAT_DIVIDER     = 3.0f;    // (20k+10k)/10k
const float    VBAT_CAL         = 1.00f;   // trim against a multimeter
const float    VBAT_LOW         = 10.5f;   // 3.5 V/cell -> sit and disarm
const float    VBAT_PRESENT     = 7.0f;    // below this: assume no battery sense (USB bench test)
const uint32_t VBAT_LOW_MS      = 3000;

// ---------------- Timing / logging ----------------
const uint32_t LOOP_US       = 20000;      // 50 Hz control loop
const uint8_t  LOG_DIVIDER   = 5;          // CSV log every 5 loops = 10 Hz
const uint8_t  STAGGER_MS    = 60;         // servo-by-servo power-up delay

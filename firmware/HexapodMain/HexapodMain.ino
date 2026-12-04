/*
 * ===================== HEXAPOD MAIN CONTROLLER =====================
 * Arduino Mega 2560 + 2x PCA9685 + 18x MG995 + MPU6050 + NRF24L01 + 2x IR
 *
 * Modes (selected by remote toggle 1):
 *   MANUAL     : joysticks drive the robot, heading PID keeps it straight
 *   AUTONOMOUS : walks forward, IR sensors trigger IMU-PID-controlled turns
 * Remote toggle 2 = ARM (stand up) / DISARM (sit down, servos limp)
 *
 * Pipeline (50 Hz):
 *   radio -> mode logic -> PID (heading, levelling) -> tripod gait
 *   -> inverse kinematics -> calibration -> PCA9685 -> servos
 *
 * Libraries: RF24 (TMRh20), Adafruit PWM Servo Driver Library
 * Serial 115200: CSV log for report plots (see LOG header line)
 */

#include <Wire.h>
#include <SPI.h>
#include <RF24.h>
#include <Adafruit_PWMServoDriver.h>
#include "Config.h"
#include "Protocol.h"

Adafruit_PWMServoDriver pcaL(0x40);   // left legs
Adafruit_PWMServoDriver pcaR(0x41);   // right legs
RF24 radio(PIN_NRF_CE, PIN_NRF_CSN);

// =================================================================
//                              PID
// =================================================================
struct PID {
  float kp, ki, kd, outLim, iLim;
  float integ, prevMeas;
  bool first;
  PID(float p, float i, float d, float ol, float il)
    : kp(p), ki(i), kd(d), outLim(ol), iLim(il), integ(0), prevMeas(0), first(true) {}
  void reset() { integ = 0; first = true; }
  // err = setpoint - measurement. Derivative on measurement (no kick on setpoint jumps).
  float update(float err, float meas, float dt) {
    integ = constrain(integ + ki * err * dt, -iLim, iLim);       // anti-windup clamp
    float deriv = first ? 0.0f : -(meas - prevMeas) / dt;
    first = false;
    prevMeas = meas;
    return constrain(kp * err + integ + kd * deriv, -outLim, outLim);
  }
};

PID headingPid(HDG_KP, HDG_KI, HDG_KD, WZ_MAX_DPS, HDG_I_MAX);
PID rollPid (LVL_KP, LVL_KI, LVL_KD, LVL_MAX_DEG, LVL_MAX_DEG);
PID pitchPid(LVL_KP, LVL_KI, LVL_KD, LVL_MAX_DEG, LVL_MAX_DEG);

// =================================================================
//                         IMU (MPU6050)
// =================================================================
const uint8_t MPU_ADDR = 0x68;
struct {
  float roll = 0, pitch = 0, yaw = 0;   // deg; yaw is continuous (not wrapped)
  float bx = 0, by = 0, bz = 0;         // gyro bias (raw)
  bool ok = false;
} imu;

void mpuWrite(uint8_t reg, uint8_t val) {
  Wire.beginTransmission(MPU_ADDR); Wire.write(reg); Wire.write(val); Wire.endTransmission();
}

bool mpuReadRaw(int16_t a[3], int16_t g[3]) {
  Wire.beginTransmission(MPU_ADDR);
  Wire.write(0x3B);
  if (Wire.endTransmission(false) != 0) return false;
  if (Wire.requestFrom(MPU_ADDR, (uint8_t)14) != 14) return false;
  for (uint8_t i = 0; i < 3; i++) a[i] = (Wire.read() << 8) | Wire.read();
  Wire.read(); Wire.read();                              // temperature
  for (uint8_t i = 0; i < 3; i++) g[i] = (Wire.read() << 8) | Wire.read();
  return true;
}

bool imuInit() {
  Wire.beginTransmission(MPU_ADDR); Wire.write(0x6B); Wire.write(0x00);   // wake
  if (Wire.endTransmission() != 0) return false;
  delay(50);
  mpuWrite(0x1A, 0x03);   // DLPF 44 Hz -> filters servo vibration
  mpuWrite(0x1B, 0x08);   // gyro  +-500 dps (65.5 LSB/dps)
  mpuWrite(0x1C, 0x00);   // accel +-2 g   (16384 LSB/g)

  // Gyro bias calibration: robot must be STILL (~1.5 s)
  long sx = 0, sy = 0, sz = 0; int16_t a[3], g[3]; const int N = 500;
  for (int i = 0; i < N; i++) {
    if (!mpuReadRaw(a, g)) return false;
    sx += g[0]; sy += g[1]; sz += g[2];
    delay(3);
  }
  imu.bx = sx / (float)N; imu.by = sy / (float)N; imu.bz = sz / (float)N;
  // initial attitude from accelerometer
  mpuReadRaw(a, g);
  imu.roll  = IMU_ROLL_SIGN  * atan2((float)a[1], (float)a[2]) * RAD_TO_DEG;
  imu.pitch = IMU_PITCH_SIGN * atan2((float)a[0], sqrt((float)a[1]*a[1] + (float)a[2]*a[2])) * RAD_TO_DEG;
  imu.yaw = 0;
  return true;
}

void imuUpdate(float dt) {
  int16_t a[3], g[3];
  if (!mpuReadRaw(a, g)) { imu.ok = false; return; }
  const float GS = 65.5f;
  float gx = (g[0] - imu.bx) / GS, gy = (g[1] - imu.by) / GS, gz = (g[2] - imu.bz) / GS;
  float accRoll  = atan2((float)a[1], (float)a[2]) * RAD_TO_DEG;
  float accPitch = atan2((float)a[0], sqrt((float)a[1]*a[1] + (float)a[2]*a[2])) * RAD_TO_DEG;
  // Complementary filter: gyro for short term, accelerometer for long term
  imu.roll  = COMP_ALPHA * (imu.roll  + IMU_ROLL_SIGN  * gx * dt) + (1 - COMP_ALPHA) * IMU_ROLL_SIGN  * accRoll;
  imu.pitch = COMP_ALPHA * (imu.pitch - IMU_PITCH_SIGN * gy * dt) + (1 - COMP_ALPHA) * IMU_PITCH_SIGN * accPitch;
  if (fabs(gz) > 0.3f) imu.yaw += IMU_YAW_SIGN * gz * dt;      // small deadband vs drift
}

// =================================================================
//                     SERVO OUTPUT + KINEMATICS
// =================================================================
bool servosOn = false;

void allServosOff() {
  for (uint8_t i = 0; i < 16; i++) { pcaL.setPWM(i, 0, 4096); pcaR.setPWM(i, 0, 4096); }
}

void writeJoint(uint8_t leg, uint8_t j, float deg) {
  uint8_t idx = leg * 3 + j;
  deg = constrain(deg, JOINT_MIN[j], JOINT_MAX[j]);
  int us = NEUTRAL_US[idx] + (int)(DIR_SIGN[idx] * deg * US_PER_DEG);
  us = constrain(us, 500, 2500);
  if (idx < 9) pcaL.writeMicroseconds(idx, us);
  else         pcaR.writeMicroseconds(idx - 9, us);
}

// Inverse kinematics for one leg. Foot (fx,fy,fz) in body frame (mm).
// Outputs joint angles (deg) relative to the calibration reference pose:
//   coxa  + = leg forward, femur + = up, tibia + = foot outward (knee opens)
bool legIK(uint8_t leg, float fx, float fy, float fz, float ang[3]) {
  float dx = fx - LEG_X[leg], dy = fy - LEG_Y[leg];
  float m = LEG_MOUNT_DEG[leg] * DEG_TO_RAD;
  float lx =  dx * cos(m) + dy * sin(m);         // into leg frame
  float ly = -dx * sin(m) + dy * cos(m);
  float coxa = atan2(ly, lx);                    // CCW +
  float r = sqrt(lx * lx + ly * ly) - L_COXA;    // horizontal femur-joint -> foot
  float z = fz;                                  // negative = below
  float d = sqrt(r * r + z * z);
  const float dMin = fabs(L_TIBIA - L_FEMUR) + 1.0f, dMax = L_FEMUR + L_TIBIA - 1.0f;
  bool reachable = (d >= dMin && d <= dMax);
  d = constrain(d, dMin, dMax);
  float a1 = atan2(z, r);
  float a2 = acos(constrain((L_FEMUR*L_FEMUR + d*d - L_TIBIA*L_TIBIA) / (2*L_FEMUR*d), -1.0f, 1.0f));
  float knee = acos(constrain((L_FEMUR*L_FEMUR + L_TIBIA*L_TIBIA - d*d) / (2*L_FEMUR*L_TIBIA), -1.0f, 1.0f));
  // Left legs: CCW rotation = backward, so flip to keep "+ = forward" on both sides
  ang[0] = (leg < 3 ? -1.0f : 1.0f) * coxa * RAD_TO_DEG;
  ang[1] = (a1 + a2) * RAD_TO_DEG;
  ang[2] = (knee - HALF_PI) * RAD_TO_DEG;
  return reachable;
}

void setFoot(uint8_t leg, float fx, float fy, float fz) {
  float ang[3];
  legIK(leg, fx, fy, fz, ang);
  for (uint8_t j = 0; j < 3; j++) writeJoint(leg, j, ang[j]);
}

// Neutral foot position for a given reach/height
void neutralFoot(uint8_t leg, float reach, float height, float &x, float &y, float &z) {
  float m = LEG_MOUNT_DEG[leg] * DEG_TO_RAD;
  float R = L_COXA + reach;
  x = LEG_X[leg] + R * cos(m);
  y = LEG_Y[leg] + R * sin(m);
  z = -height;
}

// =================================================================
//                          TRIPOD GAIT
// =================================================================
// Tripod A = LF(0), LR(2), RM(4) ; Tripod B = LM(1), RF(3), RR(5)
const float LEG_PHASE[6] = { 0.0f, 0.5f, 0.0f, 0.5f, 0.0f, 0.5f };
float gaitPhase = 0;       // 0..1
float liftScale = 0;       // 0..1, fades leg lifting in/out
float vxF = 0, vyF = 0, wzF = 0;   // smoothed commands (mm/s, mm/s, deg/s)
float poseBlend = 0;       // 0 = sit, 1 = stand
float bodyHeight = STAND_HEIGHT;
float lvlRollDeg = 0, lvlPitchDeg = 0;

bool isMoving() { return fabs(vxF) > 3 || fabs(vyF) > 3 || fabs(wzF) > 1; }

void gaitUpdate(float vx, float vy, float wzDeg, float dt) {
  // low-pass the commands so stride changes are smooth
  float k = dt / (CMD_SMOOTH_S + dt);
  vxF += k * (vx - vxF); vyF += k * (vy - vyF); wzF += k * (wzDeg - wzF);

  bool moving = isMoving();
  liftScale += (moving ? 1 : -1) * dt / 0.25f;
  liftScale = constrain(liftScale, 0.0f, 1.0f);
  if (moving || liftScale > 0) gaitPhase = fmod(gaitPhase + dt / GAIT_PERIOD_S, 1.0f);

  float reach  = SIT_REACH + (STAND_REACH - SIT_REACH) * poseBlend;
  float height = SIT_HEIGHT + (bodyHeight - SIT_HEIGHT) * poseBlend;
  float wz = wzF * DEG_TO_RAD, halfT = GAIT_PERIOD_S * 0.5f;

  // stride vectors for each leg, scaled together so none exceeds MAX_STRIDE
  float nx[6], ny[6], nz[6], sx[6], sy[6], maxS = 0;
  for (uint8_t L = 0; L < 6; L++) {
    neutralFoot(L, reach, height, nx[L], ny[L], nz[L]);
    sx[L] = (vxF - wz * ny[L]) * halfT;
    sy[L] = (vyF + wz * nx[L]) * halfT;
    maxS = max(maxS, sqrt(sx[L]*sx[L] + sy[L]*sy[L]));
  }
  float sc = (maxS > MAX_STRIDE) ? MAX_STRIDE / maxS : 1.0f;

  float tanR = tan(lvlRollDeg * DEG_TO_RAD), tanP = tan(lvlPitchDeg * DEG_TO_RAD);
  for (uint8_t L = 0; L < 6; L++) {
    float p = fmod(gaitPhase + LEG_PHASE[L], 1.0f), f, lift = 0;
    if (p < 0.5f) { float s = p / 0.5f; f = -0.5f + s; lift = STEP_HEIGHT * liftScale * sin(PI * s); }   // swing
    else          { float s = (p - 0.5f) / 0.5f; f = 0.5f - s; }                                         // stance
    float fx = nx[L] + sc * sx[L] * f;
    float fy = ny[L] + sc * sy[L] * f;
    float fz = nz[L] + lift - nx[L] * tanP - ny[L] * tanR;      // levelling correction
    setFoot(L, fx, fy, fz);
  }
}

// Staggered power-up into the sit pose (avoids 18-servo inrush spike)
void powerUpServos() {
  allServosOff();
  digitalWrite(PIN_OE, LOW);
  for (uint8_t L = 0; L < 6; L++) {
    float x, y, z, ang[3];
    neutralFoot(L, SIT_REACH, SIT_HEIGHT, x, y, z);
    legIK(L, x, y, z, ang);
    for (uint8_t j = 0; j < 3; j++) { writeJoint(L, j, ang[j]); delay(STAGGER_MS); }
  }
  servosOn = true;
}

void powerDownServos() {
  allServosOff();
  digitalWrite(PIN_OE, HIGH);
  servosOn = false;
}

// =================================================================
//                       STATE / SENSORS / RADIO
// =================================================================
enum RobotState : uint8_t { S_OFF, S_STANDING_UP, S_ACTIVE, S_SITTING_DOWN, S_LOWBATT_LOCK };
enum AutoState  : uint8_t { A_FORWARD, A_TURN, A_BACKUP };
const char* STATE_NAMES[] = { "OFF", "STAND_UP", "ACTIVE", "SIT_DOWN", "LOWBATT" };
const char* AUTO_NAMES[]  = { "FWD", "TURN", "BACKUP" };

RobotState state = S_OFF;
AutoState autoState = A_FORWARD;
bool autoMode = false, prevAutoMode = false;
float headingTarget = 0;
uint32_t autoTimer = 0, settleTimer = 0;

ControlPacket rc;               // last good packet
TelemetryPacket tel;
uint32_t lastPacketMs = 0;
bool linkOk = false;

uint8_t irCntL = 0, irCntR = 0;
bool obstL = false, obstR = false;

float vbat = 0;
uint32_t lowBattSince = 0;
bool lowBatt = false;

float logErr = 0, logWz = 0;    // for CSV log

void radioInit() {
  if (!radio.begin()) { Serial.println(F("# NRF24 not responding - check wiring/3.3V")); return; }
  radio.setPALevel(RF24_PA_LOW);        // raise to RF24_PA_HIGH for long range (PA+LNA)
  radio.setDataRate(RF24_250KBPS);
  radio.setChannel(RADIO_CHANNEL);
  radio.enableDynamicPayloads();
  radio.enableAckPayload();
  radio.openReadingPipe(1, RADIO_ADDR);
  radio.startListening();
  radio.writeAckPayload(1, &tel, sizeof(tel));
}

void radioUpdate() {
  while (radio.available()) {
    uint8_t len = radio.getDynamicPayloadSize();
    if (len == sizeof(ControlPacket)) {
      radio.read(&rc, sizeof(rc));
      lastPacketMs = millis();
      radio.writeAckPayload(1, &tel, sizeof(tel));     // telemetry rides on the next ACK
    } else {
      radio.flush_rx();
    }
  }
  linkOk = (millis() - lastPacketMs) < RADIO_TIMEOUT_MS && lastPacketMs != 0;
}

void sensorsUpdate() {
  irCntL = (digitalRead(PIN_IR_LEFT)  == IR_ACTIVE) ? min(irCntL + 1, 250) : 0;
  irCntR = (digitalRead(PIN_IR_RIGHT) == IR_ACTIVE) ? min(irCntR + 1, 250) : 0;
  obstL = irCntL >= IR_DEBOUNCE;
  obstR = irCntR >= IR_DEBOUNCE;

  float v = analogRead(PIN_VBAT) * (5.0f / 1023.0f) * VBAT_DIVIDER * VBAT_CAL;
  vbat = (vbat == 0) ? v : vbat + 0.05f * (v - vbat);
  if (vbat > VBAT_PRESENT && vbat < VBAT_LOW) {
    if (lowBattSince == 0) lowBattSince = millis();
    if (millis() - lowBattSince > VBAT_LOW_MS) lowBatt = true;   // latched
  } else lowBattSince = 0;
}

// ------------------- AUTONOMOUS behaviour -------------------
void autoBehaviour(float &vx, float &vy, float &wz, float dt, float speedScale) {
  float err = headingTarget - imu.yaw;
  vy = 0;
  switch (autoState) {
    case A_FORWARD:
      vx = AUTO_SPEED_MM_S * speedScale;
      if (obstL && obstR) { autoState = A_BACKUP; autoTimer = millis(); }
      else if (obstL)     { headingTarget -= TURN_ANGLE_DEG; autoState = A_TURN; autoTimer = millis(); settleTimer = 0; }
      else if (obstR)     { headingTarget += TURN_ANGLE_DEG; autoState = A_TURN; autoTimer = millis(); settleTimer = 0; }
      break;
    case A_TURN:
      vx = 0;
      if (fabs(err) < TURN_TOL_DEG) {
        if (settleTimer == 0) settleTimer = millis();
        if (millis() - settleTimer > TURN_SETTLE_MS) { autoState = A_FORWARD; headingPid.reset(); }
      } else settleTimer = 0;
      if (millis() - autoTimer > TURN_TIMEOUT_MS) { autoState = A_FORWARD; headingTarget = imu.yaw; headingPid.reset(); }
      break;
    case A_BACKUP:
      vx = -0.6f * AUTO_SPEED_MM_S * speedScale;
      if (millis() - autoTimer > BACKUP_MS) {
        headingTarget -= BACKUP_TURN_DEG;                 // turn right after backing up
        autoState = A_TURN; autoTimer = millis(); settleTimer = 0;
      }
      break;
  }
  err = headingTarget - imu.yaw;
  wz = headingPid.update(err, imu.yaw, dt);                // IMU heading PID
  logErr = err;
}

// ------------------- MANUAL control -------------------
void manualControl(float &vx, float &vy, float &wz, float dt, float speedScale) {
  vx = rc.ly / 100.0f * VMAX_MM_S * speedScale;
  vy = -rc.lx / 100.0f * VMAX_MM_S * speedScale;           // stick right = move right (-Y)
  float turnCmd = -rc.rx / 100.0f * WZ_MAX_DPS;            // stick right = turn right (CW)
  bool translating = fabs(vx) > 3 || fabs(vy) > 3;

  if (fabs(turnCmd) > 1.0f || !translating) {
    wz = turnCmd;                         // pilot is steering (or standing still)
    headingTarget = imu.yaw;              // remember heading for when they let go
    headingPid.reset();
    logErr = 0;
  } else {
    float err = headingTarget - imu.yaw;  // heading hold: walk straight
    wz = headingPid.update(err, imu.yaw, dt);
    logErr = err;
  }
}

// =================================================================
//                              SETUP
// =================================================================
void setup() {
  pinMode(PIN_OE, OUTPUT); digitalWrite(PIN_OE, HIGH);    // servos limp until armed
  pinMode(PIN_LED, OUTPUT);
  pinMode(PIN_IR_LEFT, INPUT); pinMode(PIN_IR_RIGHT, INPUT);
  Serial.begin(115200);
  Wire.begin(); Wire.setClock(400000);

  pcaL.begin(); pcaL.setOscillatorFrequency(27000000); pcaL.setPWMFreq(50);
  pcaR.begin(); pcaR.setOscillatorFrequency(27000000); pcaR.setPWMFreq(50);
  allServosOff();

  Serial.println(F("# Hexapod starting. Keep robot STILL for IMU calibration..."));
  digitalWrite(PIN_LED, HIGH);
  imu.ok = imuInit();
  digitalWrite(PIN_LED, LOW);
  Serial.println(imu.ok ? F("# IMU OK") : F("# IMU FAIL - heading PID disabled"));

  radioInit();
  Serial.println(F("LOG,t_ms,state,mode,auto,yaw,target,err,wz_cmd,roll,pitch,irL,irR,vbat,link"));
}

// =================================================================
//                              LOOP
// =================================================================
void loop() {
  static uint32_t lastUs = micros();
  static uint8_t logCnt = 0;
  uint32_t now = micros();
  if (now - lastUs < LOOP_US) return;
  float dt = (now - lastUs) * 1e-6f;
  lastUs = now;

  radioUpdate();
  if (imu.ok) imuUpdate(dt);
  sensorsUpdate();

  // Failsafe: short link loss -> stop and keep standing; long loss (>5 s) -> sit down.
  static bool armedLatched = false;
  if (linkOk) armedLatched = rc.flags & FLAG_ARMED;
  else if (millis() - lastPacketMs > 5000) armedLatched = false;
  bool armReq = armedLatched && !lowBatt;
  autoMode = linkOk && (rc.flags & FLAG_AUTO);
  if (!linkOk) { rc.lx = rc.ly = rc.rx = rc.ry = 0; }      // zero sticks -> robot stops
  float speedScale = 0.3f + 0.7f * (rc.pot1 / 255.0f);
  float targetHeight = HEIGHT_MIN + (HEIGHT_MAX - HEIGHT_MIN) * (rc.pot2 / 255.0f);
  bodyHeight += 0.05f * (targetHeight - bodyHeight);       // slow follow

  float vx = 0, vy = 0, wz = 0;

  switch (state) {
    case S_OFF:
      if (armReq) { powerUpServos(); poseBlend = 0; state = S_STANDING_UP; }
      break;

    case S_STANDING_UP:
      poseBlend += dt / POSE_TIME_S;
      if (poseBlend >= 1) { poseBlend = 1; state = S_ACTIVE; headingTarget = imu.yaw; headingPid.reset(); }
      if (!armReq) state = S_SITTING_DOWN;
      break;

    case S_ACTIVE:
      if (!armReq) { state = S_SITTING_DOWN; break; }
      if (autoMode != prevAutoMode) {                       // mode switch -> clean start
        headingTarget = imu.yaw; headingPid.reset(); autoState = A_FORWARD;
      }
      if (!imu.ok) { /* no IMU: open-loop */ }
      if (autoMode) autoBehaviour(vx, vy, wz, dt, speedScale);
      else          manualControl(vx, vy, wz, dt, speedScale);
      if (!imu.ok && autoMode) wz = 0;
      break;

    case S_SITTING_DOWN:
      if (!isMoving() && liftScale <= 0) {                  // finish steps first
        poseBlend -= dt / POSE_TIME_S;
        if (poseBlend <= 0) {
          poseBlend = 0; powerDownServos();
          state = lowBatt ? S_LOWBATT_LOCK : S_OFF;
        }
      }
      if (armReq && poseBlend > 0) state = S_STANDING_UP;
      break;

    case S_LOWBATT_LOCK:                                     // stays here until reset
      break;
  }
  if (lowBatt && (state == S_ACTIVE || state == S_STANDING_UP)) state = S_SITTING_DOWN;
  prevAutoMode = autoMode;

  // Optional body levelling PID (roll/pitch -> foot height correction)
  if (ENABLE_LEVELING && imu.ok && state == S_ACTIVE) {
    lvlRollDeg  = rollPid.update(-imu.roll,  imu.roll,  dt);
    lvlPitchDeg = pitchPid.update(-imu.pitch, imu.pitch, dt);
  } else { lvlRollDeg = lvlPitchDeg = 0; rollPid.reset(); pitchPid.reset(); }

  if (servosOn) gaitUpdate(vx, vy, wz, dt);
  logWz = wz;

  // telemetry for the remote (sent on next ACK)
  tel.vbat_mV = (uint16_t)(vbat * 1000);
  tel.yaw_x10 = (int16_t)constrain(imu.yaw * 10, -32000, 32000);
  tel.state = state;
  tel.flags = (lowBatt ? TEL_LOW_BATT : 0) | (obstL ? TEL_OBST_L : 0) |
              (obstR ? TEL_OBST_R : 0) | (imu.ok ? 0 : TEL_IMU_FAIL);

  digitalWrite(PIN_LED, linkOk ? HIGH : ((millis() / 250) & 1));

  if (++logCnt >= LOG_DIVIDER) {
    logCnt = 0;
    Serial.print(F("LOG,")); Serial.print(millis());
    Serial.print(','); Serial.print(STATE_NAMES[state]);
    Serial.print(','); Serial.print(autoMode ? F("AUTO") : F("MAN"));
    Serial.print(','); Serial.print(AUTO_NAMES[autoState]);
    Serial.print(','); Serial.print(imu.yaw, 1);
    Serial.print(','); Serial.print(headingTarget, 1);
    Serial.print(','); Serial.print(logErr, 1);
    Serial.print(','); Serial.print(logWz, 1);
    Serial.print(','); Serial.print(imu.roll, 1);
    Serial.print(','); Serial.print(imu.pitch, 1);
    Serial.print(','); Serial.print(obstL);
    Serial.print(','); Serial.print(obstR);
    Serial.print(','); Serial.print(vbat, 2);
    Serial.print(','); Serial.println(linkOk);
  }
}

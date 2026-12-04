/*
 * Hexapod Servo Calibration - Arduino Mega + 2x PCA9685 + 18x MG995
 *
 * Library: "Adafruit PWM Servo Driver Library" (Library Manager)
 * Serial Monitor: 115200 baud, line ending "Newline"
 *
 * Wiring: see docs/01_Power_and_Wiring_Architecture.md
 *   PCA #1 = 0x40 (left legs LF,LM,LR on ch 0-8)
 *   PCA #2 = 0x41 (right legs RF,RM,RR on ch 0-8) -> solder A0 pad
 *   OE of both boards -> Mega D8
 *
 * SAFETY: put the robot on a box with legs hanging free before powering servos.
 *
 * Commands (type then Enter; several can be on one line, e.g. "www"):
 *   n / b   next / previous servo
 *   0..17   (type "#5") select servo by index
 *   w / s   +10 us / -10 us
 *   e / d   +1 us  / -1 us
 *   c       move selected servo to its neutral (current trim)
 *   o       turn selected servo OFF (limp)
 *   a       power up ALL servos one-by-one at their neutral (staggered)
 *   k       kill all (OE high -> every servo limp)
 *   r       reverse direction flag of selected servo
 *   t       angle test: move selected servo neutral +500us (measure the angle!)
 *   p       print calibration table as C code to paste into main firmware
 *   h       help
 */

#include <Wire.h>
#include <Adafruit_PWMServoDriver.h>

Adafruit_PWMServoDriver pcaL(0x40);
Adafruit_PWMServoDriver pcaR(0x41);

const uint8_t OE_PIN       = 8;
const uint8_t NUM_SERVOS   = 18;
const int     US_MIN       = 500;    // hard safety limits for MG995
const int     US_MAX       = 2500;
const uint16_t STAGGER_MS  = 120;    // delay between servos on power-up

const char* NAMES[NUM_SERVOS] = {
  "LF_COXA","LF_FEMUR","LF_TIBIA",
  "LM_COXA","LM_FEMUR","LM_TIBIA",
  "LR_COXA","LR_FEMUR","LR_TIBIA",
  "RF_COXA","RF_FEMUR","RF_TIBIA",
  "RM_COXA","RM_FEMUR","RM_TIBIA",
  "RR_COXA","RR_FEMUR","RR_TIBIA"
};

int   neutralUs[NUM_SERVOS];   // pulse width at the reference pose
int8_t dirSign[NUM_SERVOS];    // +1 or -1
int   currentUs[NUM_SERVOS];
uint8_t sel = 0;

Adafruit_PWMServoDriver& boardOf(uint8_t i) { return (i < 9) ? pcaL : pcaR; }
uint8_t channelOf(uint8_t i)                { return i % 9; }

void writeServo(uint8_t i, int us) {
  us = constrain(us, US_MIN, US_MAX);
  currentUs[i] = us;
  boardOf(i).writeMicroseconds(channelOf(i), us);
}

void servoOff(uint8_t i) {
  boardOf(i).setPWM(channelOf(i), 0, 4096);   // full OFF -> no pulse -> limp
}

void allOff() {
  for (uint8_t i = 0; i < NUM_SERVOS; i++) servoOff(i);
}

void showSel() {
  Serial.print(F("> [")); Serial.print(sel); Serial.print(F("] "));
  Serial.print(NAMES[sel]);
  Serial.print(F("  neutral=")); Serial.print(neutralUs[sel]);
  Serial.print(F("us  dir=")); Serial.println(dirSign[sel] > 0 ? "+1" : "-1");
}

void printTable() {
  Serial.println(F("\n// ---- paste into main firmware ----"));
  Serial.print(F("const int NEUTRAL_US[18] = {"));
  for (uint8_t i = 0; i < NUM_SERVOS; i++) {
    if (i % 3 == 0) Serial.print(F("\n  "));
    Serial.print(neutralUs[i]); if (i < NUM_SERVOS - 1) Serial.print(F(", "));
  }
  Serial.println(F("\n};"));
  Serial.print(F("const int8_t DIR_SIGN[18] = {"));
  for (uint8_t i = 0; i < NUM_SERVOS; i++) {
    if (i % 3 == 0) Serial.print(F("\n  "));
    Serial.print(dirSign[i]); if (i < NUM_SERVOS - 1) Serial.print(F(", "));
  }
  Serial.println(F("\n};\n// ----------------------------------"));
}

void help() {
  Serial.println(F(
    "\nn/b next/prev | #<i> select | w/s +-10us | e/d +-1us | c center\n"
    "o off | a all on (staggered) | k kill all | r reverse dir\n"
    "t +500us angle test | p print table | h help"));
}

void setup() {
  pinMode(OE_PIN, OUTPUT);
  digitalWrite(OE_PIN, HIGH);          // outputs disabled during init

  Serial.begin(115200);
  Wire.begin();
  Wire.setClock(400000);

  Adafruit_PWMServoDriver* boards[2] = {&pcaL, &pcaR};
  for (uint8_t b = 0; b < 2; b++) {
    Adafruit_PWMServoDriver* p = boards[b];
    p->begin();
    p->setOscillatorFrequency(27000000); // tweak 25-27 MHz if pulses measure off
    p->setPWMFreq(50);
  }

  for (uint8_t i = 0; i < NUM_SERVOS; i++) {
    neutralUs[i] = 1500; dirSign[i] = 1; currentUs[i] = 1500;
  }
  allOff();
  digitalWrite(OE_PIN, LOW);           // enabled, but every channel is OFF (limp)

  Serial.println(F("Hexapod servo calibration ready. All servos limp."));
  help();
  showSel();
}

void loop() {
  if (!Serial.available()) return;
  String line = Serial.readStringUntil('\n');
  line.trim();

  if (line.startsWith("#")) {
    int idx = line.substring(1).toInt();
    if (idx >= 0 && idx < NUM_SERVOS) { sel = idx; showSel(); }
    return;
  }

  for (unsigned int k = 0; k < line.length(); k++) {
    char c = line[k];
    switch (c) {
      case 'n': sel = (sel + 1) % NUM_SERVOS; showSel(); break;
      case 'b': sel = (sel + NUM_SERVOS - 1) % NUM_SERVOS; showSel(); break;
      case 'w': neutralUs[sel] += 10; writeServo(sel, neutralUs[sel]); break;
      case 's': neutralUs[sel] -= 10; writeServo(sel, neutralUs[sel]); break;
      case 'e': neutralUs[sel] += 1;  writeServo(sel, neutralUs[sel]); break;
      case 'd': neutralUs[sel] -= 1;  writeServo(sel, neutralUs[sel]); break;
      case 'c': writeServo(sel, neutralUs[sel]); break;
      case 'o': servoOff(sel); Serial.println(F("servo off")); break;
      case 'r': dirSign[sel] = -dirSign[sel]; showSel(); break;
      case 't':
        writeServo(sel, neutralUs[sel] + 500);
        Serial.println(F("Moved +500us. Measure angle A -> us_per_deg = 500 / A"));
        break;
      case 'a':
        digitalWrite(OE_PIN, LOW);
        for (uint8_t i = 0; i < NUM_SERVOS; i++) {
          writeServo(i, neutralUs[i]);
          delay(STAGGER_MS);           // avoid 18-servo inrush spike
        }
        Serial.println(F("All servos at neutral."));
        break;
      case 'k': digitalWrite(OE_PIN, HIGH); allOff(); digitalWrite(OE_PIN, LOW);
                Serial.println(F("ALL OFF")); break;
      case 'p': printTable(); break;
      case 'h': help(); break;
      default: break;
    }
  }
  if (line.indexOf('w') >= 0 || line.indexOf('s') >= 0 ||
      line.indexOf('e') >= 0 || line.indexOf('d') >= 0) showSel();
}

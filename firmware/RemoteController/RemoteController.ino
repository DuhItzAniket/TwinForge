/*
 * ===================== HEXAPOD REMOTE CONTROLLER =====================
 * Arduino Uno + NRF24L01+PA+LNA + 2 joysticks + 2 pots + 2 toggles + LED + buzzer
 *
 * Toggle 1 (D4) : MANUAL / AUTONOMOUS
 * Toggle 2 (D5) : ARM (robot stands) / DISARM (robot sits, servos limp)
 * Pot 1    (A4) : speed
 * Pot 2    (A5) : body height
 * Left stick    : forward/back + strafe     Right stick X: turn
 *
 * LED    : solid = linked & armed | off = linked & disarmed
 *          slow blink = AUTO mode | fast blink = NO LINK
 * Buzzer : chirp on mode change / arm, beeps when link lost, long beeps on robot low battery
 *
 * Safety: if ARM is ON at power-up, you must switch it OFF once before the robot can arm.
 */

#include <SPI.h>
#include <RF24.h>
#include "Protocol.h"

// ---------------- Pins ----------------
const uint8_t PIN_LX = A0, PIN_LY = A1, PIN_RX = A2, PIN_RY = A3;
const uint8_t PIN_POT1 = A4, PIN_POT2 = A5;
const uint8_t PIN_BTN1 = 2, PIN_BTN2 = 3;
const uint8_t PIN_SW_MODE = 4, PIN_SW_ARM = 5;
const uint8_t PIN_LED = 6, PIN_BUZZ = 7;
const uint8_t PIN_CE = 9, PIN_CSN = 10;

// Flip if a stick axis moves the robot the wrong way
const bool INV_LX = false, INV_LY = false, INV_RX = false, INV_RY = false;
const int  DEADBAND = 8;          // percent
// Toggle switches wired to GND with INPUT_PULLUP: closed (LOW) = ON
const bool SWITCH_ON_LEVEL = LOW;

RF24 radio(PIN_CE, PIN_CSN);
ControlPacket pkt;
TelemetryPacket tel;

int center[4];
uint32_t lastAckMs = 0;
bool armInterlock = true;         // true until ARM seen OFF once
bool prevAuto = false, prevArmed = false, prevLink = false;

// -------- non-blocking buzzer --------
uint32_t buzzOffAt = 0;
void beep(uint16_t ms, uint16_t freq = 2500) { tone(PIN_BUZZ, freq); buzzOffAt = millis() + ms; }
void buzzerUpdate() { if (buzzOffAt && millis() > buzzOffAt) { noTone(PIN_BUZZ); buzzOffAt = 0; } }

int8_t readAxis(uint8_t pin, int c, bool inv) {
  int raw = analogRead(pin) - c;                       // about -512..+511
  int pct = (raw >= 0) ? map(raw, 0, 1023 - c, 0, 100) : map(raw, -c, 0, -100, 0);
  pct = constrain(pct, -100, 100);
  if (abs(pct) < DEADBAND) pct = 0;
  return inv ? -pct : pct;
}

void setup() {
  Serial.begin(115200);
  pinMode(PIN_BTN1, INPUT_PULLUP); pinMode(PIN_BTN2, INPUT_PULLUP);
  pinMode(PIN_SW_MODE, INPUT_PULLUP); pinMode(PIN_SW_ARM, INPUT_PULLUP);
  pinMode(PIN_LED, OUTPUT); pinMode(PIN_BUZZ, OUTPUT);

  // Joystick centre calibration: don't touch the sticks during power-up
  const uint8_t ax[4] = { PIN_LX, PIN_LY, PIN_RX, PIN_RY };
  for (uint8_t i = 0; i < 4; i++) {
    long s = 0;
    for (uint8_t k = 0; k < 32; k++) { s += analogRead(ax[i]); delay(2); }
    center[i] = s / 32;
  }

  if (!radio.begin()) {
    Serial.println(F("NRF24 not responding"));
    while (true) { digitalWrite(PIN_LED, (millis() / 100) & 1); tone(PIN_BUZZ, 800, 50); delay(400); }
  }
  radio.setPALevel(RF24_PA_LOW);      // raise to RF24_PA_HIGH for long range
  radio.setDataRate(RF24_250KBPS);
  radio.setChannel(RADIO_CHANNEL);
  radio.enableDynamicPayloads();
  radio.enableAckPayload();
  radio.setRetries(3, 5);
  radio.openWritingPipe(RADIO_ADDR);
  radio.stopListening();

  beep(80); delay(120); beep(80);
}

void loop() {
  static uint32_t last = 0;
  buzzerUpdate();
  if (millis() - last < 20) return;   // 50 Hz
  last = millis();

  bool swAuto  = digitalRead(PIN_SW_MODE) == SWITCH_ON_LEVEL;
  bool swArmed = digitalRead(PIN_SW_ARM)  == SWITCH_ON_LEVEL;
  if (!swArmed) armInterlock = false;
  bool armed = swArmed && !armInterlock;

  pkt.lx = readAxis(PIN_LX, center[0], INV_LX);
  pkt.ly = readAxis(PIN_LY, center[1], INV_LY);
  pkt.rx = readAxis(PIN_RX, center[2], INV_RX);
  pkt.ry = readAxis(PIN_RY, center[3], INV_RY);
  pkt.pot1 = analogRead(PIN_POT1) >> 2;
  pkt.pot2 = analogRead(PIN_POT2) >> 2;
  pkt.flags = (swAuto ? FLAG_AUTO : 0) | (armed ? FLAG_ARMED : 0) |
              (digitalRead(PIN_BTN1) == LOW ? FLAG_BTN1 : 0) |
              (digitalRead(PIN_BTN2) == LOW ? FLAG_BTN2 : 0);
  pkt.seq++;

  if (radio.write(&pkt, sizeof(pkt))) {
    lastAckMs = millis();
    if (radio.available()) {
      if (radio.getDynamicPayloadSize() == sizeof(tel)) radio.read(&tel, sizeof(tel));
      else radio.flush_rx();
    }
  }
  bool link = millis() - lastAckMs < 300;

  // ---- feedback ----
  if (swAuto != prevAuto)   beep(swAuto ? 200 : 60, swAuto ? 3000 : 2000);
  if (armed != prevArmed)   beep(150, armed ? 3200 : 1500);
  if (prevLink && !link)    beep(400, 1000);
  if (!link && (millis() / 500) % 4 == 0 && !buzzOffAt) beep(40, 1000);       // periodic "no link"
  if (link && (tel.flags & TEL_LOW_BATT) && (millis() / 1000) % 3 == 0 && !buzzOffAt) beep(600, 900);
  prevAuto = swAuto; prevArmed = armed; prevLink = link;

  bool led;
  if (!link)        led = (millis() / 100) & 1;    // fast blink
  else if (swAuto)  led = (millis() / 500) & 1;    // slow blink
  else              led = armed;
  digitalWrite(PIN_LED, led);

  // debug: robot battery + yaw
  static uint8_t dbg = 0;
  if (++dbg >= 25) {
    dbg = 0;
    Serial.print(F("link=")); Serial.print(link);
    Serial.print(F(" vbat=")); Serial.print(tel.vbat_mV / 1000.0, 2);
    Serial.print(F(" yaw=")); Serial.print(tel.yaw_x10 / 10.0, 1);
    Serial.print(F(" state=")); Serial.print(tel.state);
    Serial.print(F(" armed=")); Serial.print(armed);
    Serial.print(F(" auto=")); Serial.println(swAuto);
  }
}

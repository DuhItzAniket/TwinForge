// Radio protocol shared by HexapodMain and RemoteController.
// Keep BOTH copies of this file identical.
#pragma once
#include <stdint.h>

static const uint8_t RADIO_ADDR[6] = "HEX01";
static const uint8_t RADIO_CHANNEL = 90;     // 2.490 GHz, away from most Wi-Fi

// Remote -> Hexapod (sent at 50 Hz)
struct __attribute__((packed)) ControlPacket {
  int8_t  lx, ly;        // left joystick  -100..100  (ly = forward/back, lx = strafe)
  int8_t  rx, ry;        // right joystick -100..100  (rx = turn)
  uint8_t pot1, pot2;    // 0..255 (pot1 = speed, pot2 = body height)
  uint8_t flags;
  uint8_t seq;
};
#define FLAG_AUTO   0x01   // toggle 1: 0 = MANUAL, 1 = AUTONOMOUS
#define FLAG_ARMED  0x02   // toggle 2: servos enabled
#define FLAG_BTN1   0x04
#define FLAG_BTN2   0x08

// Hexapod -> Remote (returned in the ACK payload)
struct __attribute__((packed)) TelemetryPacket {
  uint16_t vbat_mV;
  int16_t  yaw_x10;      // degrees * 10
  uint8_t  state;        // see RobotState in HexapodMain
  uint8_t  flags;
};
#define TEL_LOW_BATT  0x01
#define TEL_OBST_L    0x02
#define TEL_OBST_R    0x04
#define TEL_IMU_FAIL  0x08

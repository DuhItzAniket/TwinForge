# Mk2 sensor suite: simulated sensors and plugins

The digital twin started as a calibration tool for the real 18-servo hexapod. This package
turns it into a **hardware test bench** as well. You can add any sensor as a few lines of
configuration or as a one-file plugin, then evaluate it in simulation before buying or
wiring it. The evaluation covers its data, its noise, and its mass, power, pin and bus
budget (see `hexapod_twin/hardware`).

> **Honesty note.** Every sensor here is **simulated**. Each one uses a noise and error
> model built from **typical datasheet values**, and all such values are **approximate**.
> The suite belongs to the *Mk2 virtual prototype*, which has **not** been built as hardware. The per-world sites
> (altitude, temperature, magnetic field, sky view) are plausible approximations, not
> surveyed data. The firmware-faithful control loop is **unchanged**: the new sensors are
> observational only. They are visualised, logged and exported, but never feed the PID or
> the IR avoidance logic. The default config (`configs/hexapod_default.json`) has no extra
> sensors, so it stays bit-identical to the calibrated twin (`tests/test_baseline.py`).

## Quick start

```powershell
# the showcase window: 3D view on the left, ground-station dashboard on the right
.venv\Scripts\python.exe -m hexapod_twin.sensors.lab --world forest
#   keys: A/Space arm, X/M mode, WASD/stick walk, T thermal view, F5 CSV log, F12 screenshot

# the Studio hardware tab: parts, sensors, live validation and BOM
.venv\Scripts\python.exe -m hexapod_twin.studio.hardware_tab
```

```python
from hexapod_twin.config import RobotConfig
from hexapod_twin.simulation import HexapodSim
cfg = RobotConfig.load("configs/hexapod_mk2_sensors.json")
sim = HexapodSim(cfg, "grassland")
sim.stand_up()
sim.sensors.latest["gps"].values      # {"lat": 12.92..., "lon": 77.50..., "hdop": 0.9, ...}
sim.sensors.to_csv("sensors.csv")     # flat scalar log at 10 Hz
```

## Built-in sensors

Every reading is a `Reading(name, type, t, values, units, image, valid, extra)`. Scalars go in
`values`, which is what gets logged. Arrays and images go in `extra` and `image`. All rates
can be changed with the `rate_hz` parameter.

| type | example part (interface) | model in one line | main outputs |
|---|---|---|---|
| `ir_ring` | 8x VL53L0X ToF via TCA9548A (I2C 0x29), or Sharp GP2Y0A21 (analog) | N cones of rays around the shell, group-0 obstacles like the firmware IR; range scales with √reflectance; dropouts | `s0_mm`..`sN_mm`, `min_mm`, `min_bearing_deg`, `n_detect` |
| `ultrasonic` | HC-SR04 (TRIG/ECHO, 5 V) | 15° cone; specular misses on angled walls; soft surfaces absorb; speed of sound from the ambient temperature (no echo on Mars) | `range_mm`, `true_mm`, `echo`, `sound_speed_m_s` |
| `lidar2d` | RPLIDAR A1M8 (UART 115200) | 360 beams at 5.5 Hz, swept head (motion skew), `mj_multiRay`, ±1 % noise, dark targets drop out | `min_m`, `front/left/back/right_m`, `valid_pct`; `extra.ranges_m` |
| `magnetometer` | QMC5883L / GY-271 (I2C 0x0D) | MuJoCo `magnetometer` with the per-world field; hard/soft iron, servo-current interference; tilt-compensated heading | `mx/my/mz_ut`, `heading_deg`, `true_heading_deg`, `heading_err_deg` |
| `gps` | u-blox NEO-6M (UART 9600); optional RTK | exact ENU→WGS84; Gauss-Markov error (CEP 2.5 m); fix/sats/HDOP from the sky view (no fix indoors or on Mars); NMEA GGA | `lat`, `lon`, `alt_m`, `fix`, `sats`, `hdop`, `err_m`; `extra.nmea_gga` |
| `barometer` | Bosch BME280 (I2C 0x76) | ISA pressure at site altitude + height (≈ 11-12 Pa per metre); 1.3 Pa noise, ±0.12 hPa drift; out of range below 300 hPa | `pressure_hpa`, `rel_alt_m`, `temp_c`, `humidity_pct` |
| `temperature` | DS18B20 (1-Wire) + 10 k NTC on the buck | ambient probe; buck heatsink from `power.BuckThermal`; 18 servo windings as I²R thermal RC estimates | `ambient_c`, `buck_c`, `servo_max_c`; `extra.servo_c` |
| `foot_force` | 6x FSR-402 (analog) or load cells + HX711 | `mj_contactForce` per foot, rotated to the world frame; noise, saturation, 10-bit ADC; centre of pressure | `<leg>_n`, `sum_n` (≈ m·g standing), `cop_x/y_mm` |
| `servo_feedback` | Dynamixel XL430-W250 x18 (TTL 1 Mbps) | "what if we had smart servos": position, velocity, load and temperature, quantised like the XL430 registers | `max_load_pct`, `max_temp_c`; `extra.position_deg`, `load_pct` |
| `power_monitor` | TI INA219 (I2C **0x40** default) | servo-rail V/I/P from the twin's power model; shunt range and LSB; coulomb counting | `bus_v`, `current_a`, `power_w`, `energy_wh`, `soc_pct` |
| `imu9` | Bosch BNO055 (I2C 0x28) | true orientation + fusion error; calibration status 0-3 (the magnetometer needs ~270° of turning) | `heading_deg`, `roll_deg`, `pitch_deg`, quaternion, `lin_a*`, `cal_*` |
| `radio_link` | NRF24L01+PA+LNA (SPI, 3.3 V) | log-distance path loss (FSPL at 1 m = 40.2 dB at 2.44 GHz), shadowing, extra loss per obstacle crossed, packet loss | `rssi_dbm` (model), `margin_db`, `packet_loss_pct`, `link_quality_pct` |
| `rgb_camera` | Raspberry Pi Camera v2 / OV7670 | robot-mounted camera rendered by Filament (classic fallback), 320x240 at 10 Hz | `image` |
| `depth_camera` | Intel RealSense D435 (USB 3) | depth pass, 0.2-10 m, σ ∝ z², holes at edges, turbo colour map | `image`, `extra.depth_m` |
| `thermal_camera` | MLX90640 32x24 (I2C 0x33) | segmentation → temperature per surface (world material, sun, robot servos and buck from the thermal model) → blur, NETD noise, iron palette | `image`, hottest / centre temperatures |
| `gas_sensor` *(example plugin)* | Winsen MQ-135 (analog) | synthetic CO₂ plume per world, MOS lag, heater warm-up, datasheet curve fit | `co2_ppm`, `true_ppm`, `adc` |

The full Mk2 suite without cameras costs about 0.5 ms per 50 Hz control tick. A full
360-beam lidar scan takes about 0.3 ms, and headless real-time factors stay above 10x.
Cameras render on demand at 10 Hz or less, at about 5-15 ms per frame.

## Adding a sensor

### In a config file

Add an entry to the `sensors` list of any robot config. Nothing else changes: the new site,
camera and MuJoCo sensors never alter the dynamics. If you also want the sensors' **mass**
added to the torso, set `"hardware": {"apply_sensor_mass": true}` (it is false by default).

```json
"sensors": [
  {"type": "ir_ring", "name": "ir_ring", "params": {"count": 12, "model": "vl53l0x"}},
  {"type": "gps", "name": "gps", "params": {"rate_hz": 5, "rtk": true},
   "mount": {"x_mm": -55, "y_mm": -58, "z_mm": 32}},
  {"type": "ultrasonic", "name": "sonar_rear",
   "mount": {"x_mm": -127, "z_mm": 9, "yaw_deg": 180}, "enabled": true}
]
```

* `mount` is in the torso frame (X forward, Y left, Z up, mm). The angles are yaw, then pitch
  (positive = nose down), then roll. The sensor looks along its +X axis.
* `params` are listed per type in `SENSOR_TYPES[type].all_params()`, with default, min, max,
  unit and help. Out-of-range values are clamped with a warning. Unknown types are skipped
  with a warning and never crash the twin.
* `configs/hexapod_mk2_sensors.json` is the full example with all 16 sensors and the real
  as-built parts in `hardware`.

### In the Studio (hardware tab)

1. Open the tab: `python -m hexapod_twin.studio.hardware_tab` (or `--config my.json`).
2. In **SENSORS**, pick a type in the drop-down and press **+ Add**. The tick box
   enables or disables a sensor, and **Remove** deletes it.
3. Select a sensor to edit its **parameters**. The form is generated from `Sensor.PARAMS`,
   so plugins get one automatically. You can also set its **mount**, its host (the MCU or a
   co-processor) and its I2C address.
4. **LIVE VALIDATION** updates immediately. It covers mass, rail current, buck heat,
   runtime, I2C address conflicts and bus load, UARTs, pins, logic levels and MCU RAM. Every
   FAIL or WARN comes with a fix. Example: the INA219's default 0x40 collides with the left
   PCA9685, so the fix is to strap it to 0x44.
5. Export the **BOM** (Markdown/CSV) or the report, or press **Open in Sensor Lab** to drive
   the robot with that configuration.

## Writing a plugin (step by step)

A plugin is a single Python file. It is discovered automatically from these locations:

* `digital_twin/plugins/sensors/*.py` (shipped examples);
* `%LOCALAPPDATA%/TwinForge/plugins/sensors/*.py` (that is, `paths.user_data_dir()`);
* any folder listed in the `HEXAPOD_TWIN_SENSOR_PLUGINS` environment variable.

A plugin that fails to import is logged in `hexapod_twin.sensors.DISCOVERY_ERRORS` and
skipped.

**1. Create `plugins/sensors/light_sensor.py`:**

```python
"""BH1750 ambient light sensor (I2C 0x23), SIMULATED, approximate."""
import math
from hexapod_twin.sensors import Sensor
from hexapod_twin.sensors.geo import sim_environment


class LightSensor(Sensor):
    # 2. catalogue data (shown in the dashboard, the Studio and the BOM)
    TYPE = "light"                       # unique id used in configs
    LABEL = "Ambient light"
    CATEGORY = "environment"             # proximity|navigation|environment|vision|contact|power|comms|custom
    EXAMPLE_PART = "ROHM BH1750 (GY-302)"
    INTERFACE = "I2C 0x23"
    MASS_G = 1.5
    CURRENT_MA = 0.2
    DEFAULT_RATE_HZ = 5.0
    DEFAULT_MOUNT = {"x_mm": 0.0, "y_mm": 0.0, "z_mm": 30.0}
    # 3. parameters: these drive the Studio form, clamping and validation
    PARAMS = {
        "noise_pct": dict(default=1.0, min=0.0, max=20.0, unit="%", help="read noise, 1 sigma"),
    }

    # 4. optional: resolve things once the model is compiled
    def attach(self, sim):
        super().attach(sim)              # finds our site if mjcf() made one
        env = sim_environment(sim)       # per-world site (indoor lab, desert, Mars...)
        self.lux0 = 400.0 if env.get("sky", 1.0) == 0.0 else 20000.0

    # 5. called every 50 Hz control tick: rate-limit with due(), return a Reading or None
    def update(self, sim, t):
        if not self.due(t):
            return None
        _, R = self.world_pose(sim)      # sensor pose in the world
        tilt = max(0.0, R[2, 2])         # cosine of the angle between the sensor +Z and the vertical
        lux = self.lux0 * tilt * (1 + self.rng.normal(0, self.p("noise_pct") / 100))
        return self.reading(t, {"lux": round(lux, 1)}, {"lux": "lx"})
```

**2. (Optional) add MJCF.** Override `mjcf(ctx)` and return
`{"torso_xml": ..., "sensor_xml": ..., "option_attrs": {...}}`. The rules are:
- `torso_xml` may only contain sites, cameras, lights and **visual-only** geoms. Use
  `base.housing_geom()`, which sets `contype="0" conaffinity="0" mass="0"`.
- The only option a sensor may set is `magnetic`.
- A fragment that breaks these rules, or that makes the model fail to compile, is dropped
  with a warning. The sensor then keeps running from the torso pose.

**3. Use it in a config:** `{"type": "light", "name": "lux", "params": {"noise_pct": 2}}`.

**4. Check it:**

```python
from hexapod_twin import sensors as S
assert "light" in S.SENSOR_TYPES, S.DISCOVERY_ERRORS
```

The new sensor appears as a generic tile (values + sparkline) in the Sensor Lab dashboard,
in the CSV log and in the Studio sensor list. Give it an entry in
`hexapod_twin/hardware/catalog.json` (`"sensor_type": "light"`) if you also want its pins,
I2C address and price in the validator and BOM. The full worked example is
`plugins/sensors/example_gas_sensor.py`.

### Plugin rules of thumb

* Use `self.rng` (seeded from the name) for all noise, so runs are reproducible.
* Keep `update()` cheap (well under 0.1 ms). Do heavy work at a low `rate_hz`.
* Never write to `sim.data` or the controller: sensors are observers.
* If `update()` raises, the error is shown in `suite.errors`, and the sensor is disabled
  after 25 failures. Returning anything other than a `Reading` or `None` counts as an error.

## Files

| file | contents |
|---|---|
| `base.py` | `Reading`, `Sensor`, mount maths, `RayCaster`, surface table, `housing_geom` |
| `registry.py` | discovery of built-ins and plugins (`SENSOR_TYPES`) |
| `suite.py` | `SensorSuite` (update, render, CSV log, timing) and `sensor_mjcf` with fragment checks |
| `geo.py`, `noise.py` | WGS84/ENU, ISA atmosphere, geomagnetic field, per-world sites; Gauss-Markov and other noise models |
| `s_*.py` | built-in sensors |
| `vision.py` | `VisionContext` (Filament/classic offscreen renders) and the thermal scene model |
| `ui.py`, `lab.py` | `SensorDashboard` (pygame) and the standalone Sensor Lab app |

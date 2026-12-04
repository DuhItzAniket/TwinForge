# Hexapod Twin plugins

The digital twin is a hardware test bench: a new sensor can be tried in simulation (its data,
mass, current and I/O budget) before it is bought or wired. All plugin sensors are **simulated**
and **observational**. They are logged and shown, and they never feed the firmware's control loop.

## Sensor plugins

Drop a `.py` file into one of these folders:

- `digital_twin/plugins/sensors/`: shipped examples (this folder);
- `%LOCALAPPDATA%/HexapodTwin/plugins/sensors/`: your own plugins (survives app updates);
- any folder listed in the `HEXAPOD_TWIN_SENSOR_PLUGINS` environment variable (separate folders with `;`).

Every file is imported when `hexapod_twin.sensors` loads. Each `Sensor` subclass with a unique
`TYPE` is registered in `hexapod_twin.sensors.SENSOR_TYPES`. A plugin that fails to import is
reported in `hexapod_twin.sensors.DISCOVERY_ERRORS`, and the twin keeps running. Files whose
names start with `_` are skipped.

### Minimal plugin

```python
from hexapod_twin.sensors import Sensor

class LightSensor(Sensor):
    TYPE = "light_sensor"            # unique id used in the robot config
    LABEL = "Ambient light"
    CATEGORY = "custom"              # proximity | navigation | environment | vision | contact | power | comms | custom
    EXAMPLE_PART = "BH1750"
    INTERFACE = "I2C 0x23"
    MASS_G, CURRENT_MA, DEFAULT_RATE_HZ = 1.0, 0.2, 5.0
    PARAMS = {"gain": dict(default=1.0, min=0.1, max=10.0, unit="", help="optical gain")}

    def update(self, sim, t):
        if not self.due(t):                       # rate-limits to rate_hz
            return None
        pos, R = self.world_pose(sim)             # mount position/orientation in the world
        lux = 20000.0 * max(0.0, R[2, 2]) * self.p("gain") + self.rng.normal(0, 50)
        return self.reading(t, {"lux": lux}, {"lux": "lx"})
```

Then add it to a robot config (for example a copy of `configs/hexapod_mk2_sensors.json`):

```json
{"type": "light_sensor", "name": "light", "params": {"gain": 1.0},
 "mount": {"x_mm": 0, "y_mm": 0, "z_mm": 30, "roll_deg": 0, "pitch_deg": 0, "yaw_deg": 0},
 "enabled": true}
```

### What a sensor can do

| Hook | Purpose |
|---|---|
| `mjcf(ctx) -> dict` | Optional MJCF fragments: `torso_xml` (sites, cameras or visual-only geoms under the torso), `sensor_xml` (MuJoCo `<sensor>` entries) and `option_attrs` (for example `magnetic`). None of these change the dynamics. Mass is added only when `hardware.apply_sensor_mass` is true. |
| `attach(sim)` | Resolves ids after the model compiles. |
| `update(sim, t)` | Called every 20 ms control tick. Use `self.due(t)` to rate-limit, and return `self.reading(t, values, units, extra=...)`. |
| `wants_render()` / `render(sim, vision_ctx)` | For camera-like sensors (see `hexapod_twin/sensors/vision.py`). |

Useful helpers in `hexapod_twin.sensors.base`:

- `RayCaster`: `mj_multiRay` on the IR obstacle group;
- `SurfaceLookup`: the world material that a ray hit;
- `housing_geom`: a visual-only part on the robot.

`hexapod_twin.sensors.geo` has:

- the WGS84/ENU and ISA atmosphere maths;
- the per-world site environment (temperature, altitude, magnetic field, sky view), with approximate values.

### Example: `sensors/example_gas_sensor.py`

This example simulates an MQ-135 air-quality sensor:

- a synthetic CO2 plume from one source per world, using the steady advection-diffusion solution with a meandering wind;
- the MQ-135 Rs/R0 response curve, read through a 10-bit ADC;
- the slow metal-oxide response and the heater warm-up.

It is all one file, with no changes to the core.

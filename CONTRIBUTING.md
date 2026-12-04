# Contributing to TwinForge

Thanks for your interest! Bug reports, ideas and pull requests are all welcome.

## Development setup

```powershell
git clone https://github.com/DuhItzAniket/TwinForge.git
cd TwinForge\digital_twin
py -3.11 -m venv .venv
.venv\Scripts\python -m pip install -r requirements-dev.txt
.venv\Scripts\python -m pytest tests -q -m "not slow"
```

The Filament renderer needs an OpenGL 4.5 GPU. Tests that render are skipped in CI, so run them
locally before you open a pull request that touches `render/`, `app/`, `worlds/` or the vision
sensors.

## Ground rules

- **Keep the twin faithful.** `tests/test_baseline.py` checks that the canonical runs are
  bit-identical. A change that alters robot behaviour must be deliberate, explained in the pull
  request, and must update the baseline in the same commit.
- **Label simulation as simulation.** New models use typical datasheet values, name their source or
  assumption, and present derived numbers as estimates.
- **Add a test** for new behaviour. Physics and model changes need a sanity test (units, steady state,
  conservation).
- **Keep pull requests focused.** One feature or fix per pull request, with a short description and,
  for visual changes, a screenshot.

## Adding things

| You want to add… | Start here |
|---|---|
| A sensor | `digital_twin/plugins/sensors/example_gas_sensor.py` (plugin), or `hexapod_twin/sensors/s_*.py` (built-in) |
| A world | `digital_twin/hexapod_twin/worlds/AUTHORING.md` |
| An actuator, battery or regulator | `digital_twin/hexapod_twin/systems/README.md` and `hexapod_twin/hardware/catalog.json` |
| A robot | Create it in TwinForge Studio and save the JSON into `digital_twin/configs/` |

## Reporting bugs

Open an issue using the bug report template. Include the TwinForge version, your GPU, the steps to
reproduce, and the log file from `%LOCALAPPDATA%\TwinForge\logs`.

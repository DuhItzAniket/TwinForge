"""TwinForge Windows app: entry point, main menu, settings and theme (pygame).

* :mod:`hexapod_twin.app.main`      - ``python -m hexapod_twin`` / ``TwinForge.exe``
* :mod:`hexapod_twin.app.menu`      - main menu, settings, controller test, help, results, about
* :mod:`hexapod_twin.app.settings`  - :class:`Settings` (``user_data_dir()/settings.json``)
* :mod:`hexapod_twin.app.theme`     - colours, fonts and drawing helpers
* :mod:`hexapod_twin.app.simulator` - ``run_simulator(...)``, the in-sim loop and HUD (sim-hud)

Everything the app shows is a simulation (digital twin).
"""

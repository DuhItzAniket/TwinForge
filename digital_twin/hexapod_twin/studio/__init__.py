"""TwinForge Studio - customtkinter configurator for robot digital twins.

Run::

    python -m hexapod_twin.studio.app [--smoke] [--screenshot PNG_OR_DIR]

Modules: ``app`` (thin entry point, safe for multiprocessing 'spawn'),
``gui`` (the window), ``schema`` (editable parameters, presets, validation),
``previews`` (matplotlib geometry previews), ``report`` (status checks),
``jobs`` (background calibration / auto-tune / compile jobs), ``widgets``,
``theme``, ``hardware_tab`` (the Hardware & Sensors view), ``launch`` (Simulate / Sensor Lab
command lines) and ``brand`` (TwinForge names, logo, icon).

Everything shown by the Studio is a simulation / digital-twin result.
"""

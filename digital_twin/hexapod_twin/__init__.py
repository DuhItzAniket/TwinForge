"""Hexapod digital twin (MuJoCo) - mirrors firmware/HexapodMain.

Main entry points::

    from hexapod_twin.config import RobotConfig
    from hexapod_twin.simulation import HexapodSim, policies, turn_step
    from hexapod_twin.controller import Command
    from hexapod_twin.analysis import static_report, calibration_run
    from hexapod_twin.autotune import autotune_heading_pid

Everything here is a simulation (digital twin) of the real robot.
"""
__version__ = "1.0.0"

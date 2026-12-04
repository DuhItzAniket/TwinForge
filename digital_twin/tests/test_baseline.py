"""The legacy scenarios must stay bit-identical to the pre-v2 baseline.

tests/baselines/canonical_v1.json was recorded before any v2 edit:
* 120 s AUTO run in ``arena`` (policies.autonomous()), final x/y/yaw/path/qpos hash;
* 30 s ``terrain`` walk (policies.walk_forward()), final x/y/yaw/qpos hash.
qpos_hash = sum(qpos * [1, 2, ..., nq]), qpos_sum = sum(qpos).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from hexapod_twin.config import RobotConfig  # noqa: E402
from hexapod_twin.simulation import HexapodSim, policies  # noqa: E402

BASE = json.loads((ROOT / "tests" / "baselines" / "canonical_v1.json").read_text())
TOL = 1e-9


def _hash(q):
    return float(np.sum(q * np.arange(1, q.size + 1)))


def test_arena_auto_120s_bit_identical():
    sim = HexapodSim(RobotConfig.load(), scenario="arena")
    log = sim.run(120.0, policies.autonomous())
    q = sim.data.qpos
    assert log.n == BASE["n"]
    assert log.manoeuvres[-1] == BASE["manoeuvres"]
    assert log.contact_episodes[-1] == BASE["contact_episodes"]
    for key, val in (("x", log.x[-1]), ("y", log.y[-1]), ("yaw_true", log.yaw_true[-1]),
                     ("path_len", log.path_len[-1]), ("qpos_sum", float(q.sum())), ("qpos_hash", _hash(q))):
        assert abs(float(val) - BASE[key]) <= TOL, (key, float(val), BASE[key])


def test_terrain_walk_30s_bit_identical():
    sim = HexapodSim(RobotConfig.load(), scenario="terrain")
    log = sim.run(30.0, policies.walk_forward())
    b = BASE["terrain30"]
    for key, val in (("x", log.x[-1]), ("y", log.y[-1]), ("yaw", log.yaw_true[-1]), ("qpos_hash", _hash(sim.data.qpos))):
        assert abs(float(val) - b[key]) <= TOL, (key, float(val), b[key])


def test_servo_power_cut_makes_robot_limp():
    """set_servo_power(False) (buck failure scenario) drops all servo torque; the robot sinks."""
    sim = HexapodSim(RobotConfig.load(), scenario="flat")
    sim.stand_up()
    z_stand = sim.last_tel.z
    sim.set_servo_power(False)
    tel = sim.run(2.0, policies.stand())
    assert tel.servo_current_a[-1] == pytest.approx(0.0, abs=1e-9)
    assert np.allclose(sim.model.actuator_gainprm[sim.info.act_flat, 0], 0.0)
    assert tel.z[-1] < z_stand - 0.03
    sim.set_servo_power(True)
    tel = sim.run(4.0, policies.stand())
    assert tel.servo_current_a[-1] > 1.0
    sim.reset()
    assert sim.servo_power

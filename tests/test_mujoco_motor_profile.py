"""The MuJoCo kernel's motor table against the pH plant's: both runs must train on the same motors."""

import re
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "kaggle"))
import train_mujoco  # noqa: E402

MOTORS = {"__name__": "k1_motor_profile"}
exec(train_mujoco.MOTORS, MOTORS)
TABLE = MOTORS["PROFILES"]["datasheet3"]

# the older table's 0.25 * effort / kp: what the robot and every policy so far use
OLD_EFFORT = {"Hip_Pitch": 68.0, "Hip_Roll": 76.0, "Hip_Yaw": 38.3, "Knee_Pitch": 112.0, "Ankle_Pitch": 38.3,
              "Ankle_Roll": 38.3, "Shoulder": 14.0, "Elbow": 14.0, "Head": 6.0}


def servo():
    path = ROOT / "external" / "full-body" / "ph_k1" / "servo.py"
    if not path.exists():
        pytest.skip("submodule external/full-body not checked out")
    space = {"__name__": "servo"}
    exec(path.read_text(), space)
    return space


def group(joint):
    key = joint.replace("Elbow", "Shoulder")   # one actuator group: shoulders and elbows
    found = [values for pattern, values in TABLE["actuators"].items() if re.fullmatch(pattern, key)]
    assert len(found) == 1, joint
    return found[0]


def test_table_equals_the_ph_plants_datasheet3():
    ph = servo()
    profile = ph["PROFILES"]["datasheet3"]
    curves = {"Hip_Pitch": "E6408", "Hip_Roll": "E4315", "Hip_Yaw": "E4310", "Knee": "E6416", "Ankle": "E4310x2",
              "Shoulder": "R14", "Elbow": "R14", "Head": "HT4438"}
    for i, joint in enumerate(ph["JOINTS"]):
        m = group(joint)
        curve = next(profile["curve"][kind] for part, kind in curves.items() if part in joint)
        assert (m["effort"], m["speed"], m["knee_speed"]) == curve, joint
        assert (m["kp"], m["kd"], m["effort"], m["armature"]) == (
            ph["KP"][i], profile["kd"][i], profile["effort"][i], profile["armature"][i]), joint
        assert m.get("damping", 0.0) == (ph["ANKLE_PASSIVE_DAMPING"] if "Ankle" in joint else ph["JOINT_DAMPING"]), joint
    assert tuple(5.0 * n for n in TABLE["delay_steps"]) == profile["delay_ms"]


def test_action_scale_stays_the_robots():
    for joint in servo()["JOINTS"]:
        m = group(joint)
        effort = next(value for part, value in OLD_EFFORT.items() if part in joint)
        assert m["action_scale_rad"] == pytest.approx(0.25 * effort / m["kp"]), joint


def test_unknown_groups_are_refused():
    with pytest.raises(ValueError):
        MOTORS["task_cfgs"](({"actuators": [{"joints": ["Waist"]}]}, {}, {}, {}), "datasheet3")


def test_default_is_the_snapshots_table():
    assert train_mujoco.MOTOR_PROFILE == ""
    compile(train_mujoco.WRAPPER, "wrapper", "exec")

"""Exercise the home command without connecting to robot hardware."""

import importlib.util
from pathlib import Path

import numpy as np
import pytest


spec = importlib.util.spec_from_file_location(
    "go_home", Path(__file__).resolve().parents[1] / "scripts/go_home.py"
)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


class FakeRobot:
    station_model = "droid"
    joint_names = {"follower": module.JOINT_ORDER}
    native_slew_policy = {"version": 1, "speed_scale_min": 0.1}

    def __init__(self, event="native_slew_complete", final_offset=0.0):
        self.on_status = None
        self.sent = []
        self.events = []
        self.event = event
        self.final_offset = final_offset
        self.observation = {
            "follower/joint_position": module.load_home() + 0.1,
            "follower/joint_velocity": np.zeros(7),
            "follower/gripper_position": np.array([0.65]),
        }

    def step(self, action):
        assert action is None
        if self.events:
            self.on_status(*self.events.pop(0))
        return self.observation

    def slew_to(self, target, **kwargs):
        self.sent.append((target.copy(), kwargs))
        # An unrelated completion must not finish this command.
        self.events = [
            ("native_slew_complete", "unrelated", {"request_id": "other-request"}),
            (
                self.event,
                "native result",
                {
                    "request_id": kwargs["request_id"],
                    "joints": (target + self.final_offset).tolist(),
                },
            ),
        ]


def test_home_uses_saved_target_preserves_gripper_and_waits_for_matching_result():
    robot = FakeRobot(final_offset=0.002)
    previous_callback = lambda *args: None
    robot.on_status = previous_callback
    target = module.load_home()
    np.testing.assert_allclose(
        target, [0.0, -np.pi / 5, 0.0, -4 * np.pi / 5, 0.0, 3 * np.pi / 5, 0.0]
    )
    assert module.go_home(robot, target) == pytest.approx(0.002)
    assert len(robot.sent) == 1
    sent_target, command = robot.sent[0]
    np.testing.assert_array_equal(sent_target, target)
    np.testing.assert_array_equal(
        command["start"], robot.observation["follower/joint_position"]
    )
    assert command["gripper"] == command["start_gripper"] == 0.65
    assert command["speed_scale"] == 0.5
    assert not robot.events
    assert robot.on_status is previous_callback


@pytest.mark.parametrize(
    "case", ["wrong_station", "joint_order", "moving", "nan", "gripper"]
)
def test_invalid_start_sends_no_motion(case):
    robot = FakeRobot()
    if case == "wrong_station":
        robot.station_model = "other"
    elif case == "joint_order":
        robot.joint_names = {"follower": module.JOINT_ORDER[::-1]}
    elif case == "moving":
        robot.observation["follower/joint_velocity"][0] = 0.1
    elif case == "nan":
        robot.observation["follower/joint_position"][0] = np.nan
    else:
        robot.observation["follower/gripper_position"][0] = 2.0
    with pytest.raises(ValueError):
        module.go_home(robot, module.load_home())
    assert not robot.sent


@pytest.mark.parametrize(
    "event, offset, message",
    [
        ("native_slew_failed", 0.0, "Home motion failed"),
        ("native_slew_complete", 0.5, "Home not reached"),
    ],
)
def test_failure_is_reported_without_retry(event, offset, message):
    robot = FakeRobot(event=event, final_offset=offset)
    with pytest.raises(RuntimeError, match=message):
        module.go_home(robot, module.load_home())
    assert len(robot.sent) == 1
    assert robot.on_status is None


def test_missing_result_times_out_without_retry(monkeypatch):
    robot = FakeRobot()
    times = iter([0.0, 151.0])
    monkeypatch.setattr(module.time, "monotonic", lambda: next(times))
    with pytest.raises(TimeoutError, match="Home result missing"):
        module.go_home(robot, module.load_home())
    assert len(robot.sent) == 1
    assert robot.on_status is None


@pytest.mark.parametrize("args", [["--speed-scale", "0"], ["--timeout", "nan"]])
def test_invalid_cli_parameters_fail_before_connection(args):
    with pytest.raises(SystemExit) as exc:
        module.main(args)
    assert exc.value.code == 2

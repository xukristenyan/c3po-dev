"""Workstation-owned motion, state and camera integration; no RPent dependency."""

from __future__ import annotations

import threading
from pathlib import Path

import numpy as np
import yaml
from scipy.spatial.transform import Rotation

from c3po import Robot

from .controller import TARGET_GAIN, DroidController, Q, finite_array
from .geometry import CuroboPlanner, PandaKinematics, pose_error
from .observation import StereoObservation


def load_config(path: str | Path) -> dict:
    """Read station configuration and resolve filesystem paths relative to it."""
    path = Path(path).expanduser().resolve()
    document = yaml.safe_load(path.read_text())
    config = document["c3po"]
    if config.get("policy_config") != "pi05_droid":
        raise ValueError("c3po integration requires official policy_config: pi05_droid")

    def resolve(value):
        target = Path(value).expanduser()
        return str(target if target.is_absolute() else path.parent / target)

    config["urdf"] = resolve(config["urdf"])
    for camera in config["cameras"].values():
        if camera.get("mask"):
            camera["mask"] = resolve(camera["mask"])
    if set(config["cameras"]) != {"wrist", "exterior"}:
        raise ValueError("Expected wrist and exterior camera roles")
    horizon = config["execute_horizon"]
    if (
        isinstance(horizon, bool)
        or not isinstance(horizon, int)
        or not 1 <= horizon <= 256
    ):
        raise ValueError("execute_horizon must be an integer in [1,256]")
    finite_array(config["home_joints"], (7,), "home_joints")
    return config


class DroidWorkstation:
    """Own the station connection; all motion requires an explicit method call."""

    def __init__(self, config: dict):
        self.config = config
        self.kinematics = PandaKinematics(config["urdf"], config["flange_to_tcp"])
        self.kinematics.check(config["home_joints"])
        self._motion_lock = threading.Lock()
        self._planner = None
        robot = Robot(host=config["host"], port=config["port"], rate=15.0)
        try:
            self.controller = DroidController(robot, check_action=self._check_action)
        except BaseException:
            robot.close()
            raise
        try:
            self.observer = StereoObservation(
                robot, config["cameras"], config["fastfs"]
            )
        except BaseException:
            self.controller.close()
            raise

    def observe(self) -> dict:
        """Return RGB-D plus current measured joints; camera/state are asynchronous."""
        views = self.observer.capture()
        return {
            "views": views,
            "state": self.controller.snapshot(),
            "robot_state_synchronized": False,
        }

    def _get_planner(self):
        if self._planner is None:
            self._planner = CuroboPlanner(self.config["curobo"], self.kinematics)
        return self._planner

    def _check_action(self, observation, action):
        reference = observation[Q] + TARGET_GAIN * action[:7]
        self.kinematics.check([observation[Q], reference])
        self._check_workspace(
            [self.kinematics.fk(observation[Q]), self.kinematics.fk(reference)]
        )

    def _check_workspace(self, poses):
        bounds = self.config["workspace"]
        for pose in poses:
            for i, axis in enumerate("xyz"):
                if (
                    pose[i, 3] < bounds[f"{axis}_min"]
                    or pose[i, 3] > bounds[f"{axis}_max"]
                ):
                    raise ValueError(f"TCP path exceeds configured {axis} workspace")

    def _execute(self, path, target):
        self._check_workspace([self.kinematics.fk(q) for q in path])
        self.controller.execute_path(path)
        actual = self.kinematics.fk(self.controller.snapshot()[Q])
        translation, rotation = pose_error(actual, target)
        return {
            "ok": True,
            "completion": "reference_dispatched",
            "position_error_m": translation,
            "rotation_error_rad": rotation,
        }

    def move_delta(self, delta) -> dict:
        """Move the TCP by base-frame metres through collision-checked IK."""
        delta = finite_array(delta, (3,), "delta_xyz")
        with self._motion_lock:
            start = self.controller.snapshot()[Q]
            target = self.kinematics.fk(start)
            target[:3, 3] += delta
            self._check_workspace([target])
            return self._execute(self._get_planner().plan(start, target), target)

    def rotate_delta(self, delta) -> dict:
        """Left-compose extrinsic xyz Euler radians, keeping TCP position fixed."""
        delta = finite_array(delta, (3,), "delta_rpy")
        with self._motion_lock:
            start = self.controller.snapshot()[Q]
            target = self.kinematics.fk(start)
            target[:3, :3] = (
                Rotation.from_euler("xyz", delta).as_matrix() @ target[:3, :3]
            )
            return self._execute(self._get_planner().plan(start, target), target)

    def home(self) -> dict:
        """Explicitly track the configured home joints; preserve the gripper target."""
        with self._motion_lock:
            start = self.controller.snapshot()[Q]
            home = np.asarray(self.config["home_joints"], float)
            path = self._get_planner().checked_path(np.vstack([start, home]))
            return self._execute(path, self.kinematics.fk(home))

    def close(self) -> None:
        """Stop execution first, then release camera and planning clients."""
        try:
            self.controller.close()
        finally:
            try:
                self.observer.close()
            finally:
                if self._planner is not None:
                    self._planner.close()

"""Workstation-owned motion, state and camera integration; no RPent dependency."""

from __future__ import annotations

import threading
import time
from pathlib import Path

import numpy as np
import yaml
from scipy.spatial.transform import Rotation

from c3po import Robot

from .controller import TARGET_GAIN, DroidController, Q, finite_array
from .geometry import CuroboPlanner, PandaKinematics, pose_error
from .observation import StereoObservation

POSITION_TOLERANCE_M = 0.005
ROTATION_TOLERANCE_RAD = 0.04
TRANSLATION_STEP_M = 0.02
ROTATION_STEP_RAD = 0.1
MOTION_TIMEOUT_S = 15.0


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

    def observe(self, *, include_depth: bool = True) -> dict:
        """Return RGB, optional depth and measured joints; capture is asynchronous."""
        views = self.observer.capture(include_depth=include_depth)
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

    def _motion_result(self, actual, target):
        translation, rotation = pose_error(actual, target)
        reached = (
            translation <= POSITION_TOLERANCE_M and rotation <= ROTATION_TOLERANCE_RAD
        )
        return {
            "ok": reached,
            "completion": "reached" if reached else "not_reached",
            "position_error_m": translation,
            "rotation_error_rad": rotation,
        }

    def _execute(self, path, target, *, deadline=None):
        self._check_workspace([self.kinematics.fk(q) for q in path])
        steps = self.controller.execute_path(path, deadline=deadline)
        # A cached pre-dispatch sample must not decide arrival or the next IK seed.
        measured = self.controller.snapshot(
            after=time.monotonic(), wait=self.controller.state_timeout
        )
        self.controller.check_cancelled()
        result = self._motion_result(self.kinematics.fk(measured[Q]), target)
        result["steps_used"] = steps
        return result

    def _move_tcp(self, target):
        """Correct bounded TCP increments from measured joints until arrival."""
        deadline = time.monotonic() + MOTION_TIMEOUT_S
        self._check_workspace([target])
        self.controller.check_cancelled()
        current = self.kinematics.fk(self.controller.snapshot()[Q])
        distance = np.max(np.abs(target[:3, 3] - current[:3, 3]))
        _, angle = pose_error(current, target)
        max_iterations = max(
            8,
            4
            * int(
                np.ceil(max(distance / TRANSLATION_STEP_M, angle / ROTATION_STEP_RAD))
            ),
        )
        iterations, steps = 0, 0
        while iterations < max_iterations and time.monotonic() < deadline:
            self.controller.check_cancelled()
            start = self.controller.snapshot()[Q]
            current = self.kinematics.fk(start)
            if self._motion_result(current, target)["ok"]:
                break
            waypoint = current.copy()
            waypoint[:3, 3] += np.clip(
                target[:3, 3] - current[:3, 3], -TRANSLATION_STEP_M, TRANSLATION_STEP_M
            )
            rotation = Rotation.from_matrix(
                target[:3, :3] @ current[:3, :3].T
            ).as_rotvec()
            angle = np.linalg.norm(rotation)
            if angle > ROTATION_STEP_RAD:
                rotation *= ROTATION_STEP_RAD / angle
            waypoint[:3, :3] = (
                Rotation.from_rotvec(rotation).as_matrix() @ current[:3, :3]
            )
            path = self._get_planner().plan(start, waypoint)
            self.controller.check_cancelled()
            # An outstanding cuRobo RPC can outlast the correction budget.
            if time.monotonic() >= deadline:
                break
            result = self._execute(path, target, deadline=deadline)
            iterations += 1
            steps += result["steps_used"]
            if result["ok"]:
                break
        self.controller.check_cancelled()
        actual = self.kinematics.fk(self.controller.snapshot()[Q])
        result = self._motion_result(actual, target)
        if not result["ok"]:
            if time.monotonic() >= deadline:
                result["completion"] = "timeout"
            elif iterations >= max_iterations:
                result["completion"] = "iteration_limit"
        result.update(correction_iterations=iterations, steps_used=steps)
        return result

    def move_delta(self, delta) -> dict:
        """Correct a base-frame TCP displacement using measured-state IK steps."""
        delta = finite_array(delta, (3,), "delta_xyz")
        with self._motion_lock:
            start = self.controller.snapshot()[Q]
            target = self.kinematics.fk(start)
            target[:3, 3] += delta
            return self._move_tcp(target)

    def rotate_delta(self, delta) -> dict:
        """Correct extrinsic xyz rotation while targeting the initial TCP position."""
        delta = finite_array(delta, (3,), "delta_rpy")
        with self._motion_lock:
            start = self.controller.snapshot()[Q]
            target = self.kinematics.fk(start)
            target[:3, :3] = (
                Rotation.from_euler("xyz", delta).as_matrix() @ target[:3, :3]
            )
            return self._move_tcp(target)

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

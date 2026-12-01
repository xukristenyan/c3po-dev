"""Panda FK, explicit flange/TCP transforms and collision-checked service planning."""

from __future__ import annotations

import uuid
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation, Slerp

from .controller import JOINT_NAMES, RATE, finite_array


def transform(value) -> np.ndarray:
    """Validate an SE(3) matrix mapping child coordinates into the parent frame."""
    matrix = finite_array(value, (4, 4), "transform")
    r = matrix[:3, :3]
    if (
        not np.allclose(matrix[3], [0, 0, 0, 1])
        or not np.allclose(r.T @ r, np.eye(3), atol=1e-6)
        or not np.isclose(np.linalg.det(r), 1.0, atol=1e-6)
    ):
        raise ValueError("Expected a rigid right-handed transform")
    return matrix


def pose7(matrix) -> np.ndarray:
    """Return xyz + xyzw quaternion in metres and unit quaternion coordinates."""
    matrix = transform(matrix)
    return np.r_[matrix[:3, 3], Rotation.from_matrix(matrix[:3, :3]).as_quat()]


def pose_error(actual, target) -> tuple[float, float]:
    """Return TCP translation norm (m) and geodesic orientation error (rad)."""
    return (
        float(np.linalg.norm(actual[:3, 3] - target[:3, 3])),
        float(Rotation.from_matrix(target[:3, :3] @ actual[:3, :3].T).magnitude()),
    )


class PandaKinematics:
    """URDF Panda chain in panda_link0, with a configured panda_link8 -> TCP."""

    def __init__(self, urdf: str | Path, flange_to_tcp):
        self.flange_to_tcp = transform(flange_to_tcp)
        joints = {
            j.attrib["name"]: j for j in ET.parse(urdf).getroot().findall("joint")
        }
        self.origins, limits = [], []
        for i in range(1, 9):
            joint = joints[f"panda_joint{i}"]
            if (
                joint.find("parent").attrib["link"],
                joint.find("child").attrib["link"],
            ) != (f"panda_link{i - 1}", f"panda_link{i}"):
                raise ValueError("URDF does not match the Panda flange chain")
            origin = joint.find("origin")
            matrix = np.eye(4)
            matrix[:3, :3] = Rotation.from_euler(
                "xyz", np.fromstring(origin.attrib.get("rpy", "0 0 0"), sep=" ")
            ).as_matrix()
            matrix[:3, 3] = np.fromstring(origin.attrib.get("xyz", "0 0 0"), sep=" ")
            self.origins.append(matrix)
            if i < 8:
                if (
                    joint.attrib["type"] != "revolute"
                    or joint.find("axis").attrib["xyz"] != "0 0 1"
                ):
                    raise ValueError("Expected Panda revolute z axes")
                limit = joint.find("limit")
                limits.append(
                    [float(limit.attrib["lower"]), float(limit.attrib["upper"])]
                )
            elif joint.attrib["type"] != "fixed":
                raise ValueError("panda_joint8 must be the fixed flange joint")
        self.limits = np.asarray(limits)

    def check(self, positions) -> None:
        """Require finite joints inside the URDF limits with a .02 rad margin."""
        q = np.asarray(positions, float)
        if (
            q.shape[-1:] != (7,)
            or not np.isfinite(q).all()
            or np.any(q < self.limits[:, 0] + 0.02)
            or np.any(q > self.limits[:, 1] - 0.02)
        ):
            raise ValueError("Panda joint limit margin exceeded")

    def fk(self, joints, *, tcp: bool = True) -> np.ndarray:
        """Compute T_base_tcp (or T_base_flange) from seven measured radians."""
        q = finite_array(joints, (7,), "joints")
        matrix = np.eye(4)
        for i, origin in enumerate(self.origins):
            matrix = matrix @ origin
            if i < 7:
                turn = np.eye(4)
                turn[:3, :3] = Rotation.from_rotvec([0.0, 0.0, q[i]]).as_matrix()
                matrix = matrix @ turn
        return matrix @ self.flange_to_tcp if tcp else matrix


def retime(
    positions, *, max_velocity: float = 0.25, max_acceleration: float = 0.5
) -> np.ndarray:
    """Sample a whole joint polyline at 15 Hz with bounded finite differences."""
    path = np.asarray(positions, float)
    if (
        path.ndim != 2
        or path.shape[1] != 7
        or not len(path)
        or not np.isfinite(path).all()
        or not np.isfinite([max_velocity, max_acceleration]).all()
        or min(max_velocity, max_acceleration) <= 0
    ):
        raise ValueError("Expected finite [N,7] path and positive timing limits")
    travel = np.max(np.abs(np.diff(path, axis=0)), axis=1)
    path = path[np.r_[True, travel > 1e-10]]
    progress = np.r_[0.0, np.cumsum(travel[travel > 1e-10])]
    if len(path) == 1:
        return path.copy()
    duration = max(1 / RATE, 1.875 * progress[-1] / max_velocity)
    for _ in range(30):
        count = int(np.ceil(duration * RATE))
        if count > 20000:
            raise ValueError("Trajectory duration exceeds the execution bound")
        t = np.linspace(0.0, 1.0, count + 1)
        sample = progress[-1] * (10 * t**3 - 15 * t**4 + 6 * t**5)
        result = np.column_stack(
            [np.interp(sample, progress, path[:, j]) for j in range(7)]
        )
        velocity = np.diff(np.vstack([result[0], result, result[-1]]), axis=0) * RATE
        acceleration = np.diff(velocity, axis=0) * RATE
        ratio = max(
            np.max(np.abs(velocity)) / max_velocity,
            np.sqrt(np.max(np.abs(acceleration)) / max_acceleration),
        )
        if ratio <= 1 + 1e-8:
            return result
        duration *= max(1.05, ratio * 1.01)
    raise RuntimeError("Trajectory retiming did not converge")


class CuroboPlanner:
    """Plan via the existing Panda/2F85 service; verify the actual retimed path.

    World scope is the configured table and robot self collision. Scene objects
    and held objects are not represented by this station profile.
    """

    def __init__(self, config: dict, kinematics: PandaKinematics):
        from robot_tools.services.curobo.client import CuroboClient
        from robot_tools.services.curobo.contract import Cuboid, World

        self.kinematics = kinematics
        self.config = config
        self.client = CuroboClient(
            host=config["host"],
            port=config["port"],
            timeout_ms=30000,
            wait=False,
            cleanup_on_close=True,
        )
        try:
            info = self.client.get_robot_info()
            if (
                info.fake
                or info.base_frame != "panda_link0"
                or info.tool_frame != "panda_link8"
                or info.joint_names != JOINT_NAMES
                or info.robot_config != config["robot_config"]
                or not {
                    "robotiq_85_left_finger_tip_link",
                    "robotiq_85_right_finger_tip_link",
                }.issubset(info.collision_links)
            ):
                raise ValueError(
                    "cuRobo service must match the configured Panda/Robotiq flange model"
                )
            if not np.allclose(
                np.asarray(info.joint_limits).T, kinematics.limits, atol=1e-4
            ):
                raise ValueError("cuRobo and local URDF joint limits differ")
            table = config["table"]
            world = World(
                obstacles=[
                    Cuboid(
                        name="table",
                        pose=np.asarray(table["pose"], np.float32),
                        dims=tuple(table["dims"]),
                    )
                ]
            )
            scene = self.client.put_scene("c3po_" + uuid.uuid4().hex, world).scene
            if scene is None:
                raise RuntimeError("cuRobo did not register the configured table")
            self.scene = scene
        except BaseException:
            self.close()
            raise

    def _context(self):
        from robot_tools.services.curobo.contract import AllowedContact, StageContext

        return StageContext(
            allowed_contacts=[
                AllowedContact(obstacle="table", robot_links=["panda_link0"])
            ]
        )

    def checked_path(self, path) -> np.ndarray:
        """Check exactly the retimed references that the executor will follow."""
        self.kinematics.check(path)
        result = retime(path, max_velocity=self.config.get("max_velocity", 0.25))
        check = self.client.check_trajectory(
            result,
            scene=self.scene,
            joint_names=JOINT_NAMES,
            context=self._context(),
            max_joint_step_rad=0.01,
        )
        if check.fake or not check.valid:
            raise RuntimeError(f"cuRobo trajectory rejected: {check.failure_code}")
        return result

    def plan(self, start, target_tcp) -> np.ndarray:
        """Solve a Cartesian TCP path with cuRobo IK and check the resulting route."""
        from robot_tools.services.curobo.contract import CartesianPath, MotionStage

        current = self.kinematics.fk(start)
        target = transform(target_tcp)
        distance, angle = pose_error(current, target)
        count = max(2, int(np.ceil(max(distance / 0.01, angle / 0.04))) + 1)
        if count > 72:
            raise ValueError("Cartesian request exceeds the 72-knot planning bound")
        fractions = np.linspace(0.0, 1.0, count)
        rotations = Slerp(
            [0.0, 1.0], Rotation.from_matrix([current[:3, :3], target[:3, :3]])
        )(fractions)
        flange_poses = []
        tcp_to_flange = np.linalg.inv(self.kinematics.flange_to_tcp)
        for fraction, rotation in zip(fractions, rotations):
            tcp = np.eye(4)
            tcp[:3, :3] = rotation.as_matrix()
            tcp[:3, 3] = current[:3, 3] * (1 - fraction) + target[:3, 3] * fraction
            pose = pose7(tcp @ tcp_to_flange)
            # robot-tools uses wxyz; RPent artifacts use xyzw.
            flange_poses.append(pose[[0, 1, 2, 6, 3, 4, 5]])
        poses = np.asarray(flange_poses, np.float32)
        context = self._context()
        stage = MotionStage(
            name="primitive",
            goal_pose=poses[-1],
            allowed_contacts=context.allowed_contacts,
            cartesian_path=CartesianPath(poses=poses, final_tolerance=(0.003, 0.03)),
        )
        response = self.client.plan_motion(
            np.asarray(start, np.float32),
            [stage],
            scene=self.scene,
            joint_names=JOINT_NAMES,
            mode="collision_aware",
        )
        if (
            response.fake
            or not response.success
            or not response.stages[0].collision_checked
        ):
            raise RuntimeError(f"cuRobo planning failed: {response.failure_code}")
        path = np.vstack([start, response.stages[0].positions])
        error = pose_error(self.kinematics.fk(path[-1]), target)
        if error[0] > 0.005 or error[1] > 0.04:
            raise RuntimeError(f"Planned TCP endpoint exceeds tolerance: {error}")
        return self.checked_path(path)

    def close(self) -> None:
        """Release this client's scene without stopping the borrowed service."""
        self.client.close()

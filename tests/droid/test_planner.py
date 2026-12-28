from types import SimpleNamespace

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

pytest.importorskip("robot_tools")

from robot_tools.services.curobo.contract import PlanMotionRequest, SceneRef

from c3po.droid.controller import JOINT_NAMES
from c3po.droid.geometry import CuroboPlanner, PandaKinematics
from c3po.droid.workstation import DroidWorkstation


@pytest.mark.parametrize("collision_valid", [True, False])
def test_curobo_frame_order_and_checks_exact_execution_path(
    monkeypatch, panda_urdf, collision_valid
):
    offset = np.eye(4)
    offset[:3, :3] = Rotation.from_euler("z", 0.3).as_matrix()
    offset[2, 3] = 0.174
    kin = PandaKinematics(panda_urdf, offset)
    start = np.array([0.0, -0.6, 0.0, -2.5, 0.0, 1.9, 0.0])
    goal = start.copy()
    goal[0] += 0.02
    recorded = {}

    class Service:
        def get_robot_info(self):
            return SimpleNamespace(
                fake=False,
                base_frame="panda_link0",
                tool_frame="panda_link8",
                joint_names=JOINT_NAMES,
                robot_config="droid.yml",
                joint_limits=kin.limits.T,
                collision_links=[
                    "robotiq_85_left_finger_tip_link",
                    "robotiq_85_right_finger_tip_link",
                ],
            )

        def put_scene(self, name, world):
            return SimpleNamespace(
                scene=SceneRef(scene_id="test-scene", version="0" * 64)
            )

        def plan_motion(self, q, stages, **kwargs):
            recorded["request"] = PlanMotionRequest(
                start_position=q, stages=stages, **kwargs
            )
            return SimpleNamespace(
                fake=False,
                success=True,
                failure_code=None,
                stages=[
                    SimpleNamespace(
                        collision_checked=False, positions=np.linspace(start, goal, 3)
                    )
                ],
            )

        def check_trajectory(self, path, **kwargs):
            recorded["checked"] = path.copy()
            return SimpleNamespace(
                fake=False,
                valid=collision_valid,
                failure_code=None if collision_valid else "collision",
            )

        def close(self):
            recorded["closed"] = True

    monkeypatch.setattr(
        "robot_tools.services.curobo.client.CuroboClient", lambda **kw: Service()
    )
    planner = CuroboPlanner(
        {
            "host": "127.0.0.1",
            "port": 1,
            "robot_config": "droid.yml",
            "table": {
                "pose": [0.0, 0.0, -0.1, 1.0, 0.0, 0.0, 0.0],
                "dims": [1.0, 1.0, 0.1],
            },
        },
        kin,
    )
    try:
        if collision_valid:
            path = planner.plan(start, kin.fk(goal))
            np.testing.assert_allclose(recorded["checked"], path)
        else:
            with pytest.raises(RuntimeError, match="trajectory rejected: collision"):
                planner.plan(start, kin.fk(goal))
        request = recorded["request"]
        assert request.mode == "ik_only"
        np.testing.assert_allclose(request.start_position, start)
        flange = kin.fk(goal, tcp=False)
        quat = Rotation.from_matrix(flange[:3, :3]).as_quat()
        expected = np.r_[flange[:3, 3], quat[[3, 0, 1, 2]]]
        np.testing.assert_allclose(request.stages[0].goal_pose, expected, atol=1e-6)
        assert request.stages[0].cartesian_path is None
        np.testing.assert_allclose(recorded["checked"][[0, -1]], [start, goal])
    finally:
        planner.close()
    assert recorded["closed"]


@pytest.mark.parametrize(
    "offset,angle,reached",
    [(0.02, 0.0, False), (0.004, 0.0, True), (0.0, 0.05, False), (0.0, 0.03, True)],
)
def test_primitive_success_requires_measured_tcp_arrival(
    panda_urdf, offset, angle, reached
):
    kin = PandaKinematics(panda_urdf, np.eye(4))
    measured = np.array([0.0, -0.6, 0.0, -2.5, 0.0, 1.9, 0.0])
    from c3po.droid.controller import Q

    station = DroidWorkstation.__new__(DroidWorkstation)
    station.config = {
        "workspace": {
            "x_min": -1.0,
            "x_max": 1.0,
            "y_min": -1.0,
            "y_max": 1.0,
            "z_min": -1.0,
            "z_max": 1.0,
        }
    }
    station.kinematics = kin
    station.controller = SimpleNamespace(
        execute_path=lambda path, **kwargs: len(path),
        snapshot=lambda **kwargs: {Q: measured},
        state_timeout=0.35,
        check_cancelled=lambda: None,
    )
    target = kin.fk(measured)
    target[0, 3] += offset
    target[:3, :3] = Rotation.from_rotvec([0, 0, angle]).as_matrix() @ target[:3, :3]
    result = station._execute(measured[None], target)
    assert result["ok"] is reached
    assert result["completion"] == ("reached" if reached else "not_reached")
    assert result["position_error_m"] == pytest.approx(offset)
    assert result["rotation_error_rad"] == pytest.approx(angle)


def test_unmodeled_service_is_rejected_before_planning(monkeypatch, panda_urdf):
    closed = []
    fake = SimpleNamespace(
        get_robot_info=lambda: SimpleNamespace(fake=True),
        close=lambda: closed.append(True),
    )
    monkeypatch.setattr(
        "robot_tools.services.curobo.client.CuroboClient", lambda **kw: fake
    )
    with pytest.raises(ValueError, match="flange model"):
        CuroboPlanner(
            {"host": "127.0.0.1", "port": 1}, PandaKinematics(panda_urdf, np.eye(4))
        )
    assert closed == [True]

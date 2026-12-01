from types import SimpleNamespace

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

pytest.importorskip("robot_tools")

from c3po.droid.controller import JOINT_NAMES
from c3po.droid.geometry import CuroboPlanner, PandaKinematics
from c3po.droid.workstation import DroidWorkstation


def test_curobo_frame_order_and_checks_exact_execution_path(monkeypatch, panda_urdf):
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
            return SimpleNamespace(scene="test-scene")

        def plan_motion(self, q, stages, **kwargs):
            recorded["stage"] = stages[0]
            return SimpleNamespace(
                fake=False,
                success=True,
                failure_code=None,
                stages=[
                    SimpleNamespace(
                        collision_checked=True, positions=np.linspace(start, goal, 3)
                    )
                ],
            )

        def check_trajectory(self, path, **kwargs):
            recorded["checked"] = path.copy()
            return SimpleNamespace(fake=False, valid=True)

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
        path = planner.plan(start, kin.fk(goal))
        np.testing.assert_allclose(recorded["checked"], path)
        flange = kin.fk(goal, tcp=False)
        quat = Rotation.from_matrix(flange[:3, :3]).as_quat()
        expected = np.r_[flange[:3, 3], quat[[3, 0, 1, 2]]]
        np.testing.assert_allclose(recorded["stage"].goal_pose, expected, atol=1e-6)
        assert recorded["stage"].cartesian_path is not None
        np.testing.assert_allclose(path[-1], goal)
    finally:
        planner.close()
    assert recorded["closed"]


def test_primitive_reports_measured_tcp_error_without_arrival_threshold(panda_urdf):
    kin = PandaKinematics(panda_urdf, np.eye(4))
    measured = np.array([0.0, -0.6, 0.0, -2.5, 0.0, 1.9, 0.0])
    from c3po.droid.controller import Q

    station = DroidWorkstation.__new__(DroidWorkstation)
    station.config = {
        "workspace": dict(
            x_min=-1.0, x_max=1.0, y_min=-1.0, y_max=1.0, z_min=-1.0, z_max=1.0
        )
    }
    station.kinematics = kin
    station.controller = SimpleNamespace(
        execute_path=lambda path: None, snapshot=lambda: {Q: measured}
    )
    target = kin.fk(measured)
    target[0, 3] += 0.02
    result = station._execute(measured[None], target)
    assert result["ok"] and result["completion"] == "reference_dispatched"
    assert result["position_error_m"] == pytest.approx(0.02)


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

"""Workstation motion and cancellation contracts without browser dependencies."""

import threading
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from c3po.droid.controller import Q
from c3po.droid.geometry import PandaKinematics, pose_error
from c3po.droid.workstation import DroidWorkstation


@pytest.mark.parametrize(
    "method,delta", [("move_delta", [0.26, 0, 0]), ("rotate_delta", [0.51, 0, 0])]
)
def test_cartesian_request_has_no_extra_adapter_magnitude_cap(
    rig, panda_urdf, method, delta
):
    from c3po.droid.geometry import PandaKinematics
    from c3po.droid.workstation import DroidWorkstation

    _, controller = rig
    station = DroidWorkstation.__new__(DroidWorkstation)
    station.controller = controller
    station.kinematics = PandaKinematics(panda_urdf, np.eye(4))
    station.config = {
        "workspace": {
            "x_min": -2,
            "x_max": 2,
            "y_min": -2,
            "y_max": 2,
            "z_min": -2,
            "z_max": 2,
        }
    }
    station._motion_lock = threading.Lock()

    class Planner:
        def plan(self, start, target):
            raise RuntimeError("request reached planner")

    station._planner = Planner()
    with pytest.raises(RuntimeError, match="reached planner"):
        getattr(station, method)(delta)


@pytest.fixture
def feedback_station(panda_urdf, monkeypatch):
    """Real Panda FK with a numerical IK service and a lagging software plant."""
    offset = np.eye(4)
    offset[2, 3] = 0.174
    kin = PandaKinematics(panda_urdf, offset)
    plant = SimpleNamespace(
        q=np.array([0.0, -0.6, 0.0, -2.5, 0.0, 1.9, 0.0]),
        fraction=0.65,
        clock=0.0,
        planning_delay=0.0,
        cancelled=False,
        cancel_during_plan=False,
        collision=False,
        plans=[],
        executions=[],
        updated_reads=0,
    )
    monkeypatch.setattr(
        "c3po.droid.workstation.time", SimpleNamespace(monotonic=lambda: plant.clock)
    )

    class Controller:
        state_timeout = 0.35

        def snapshot(self, *, wait=0.0, after=None):
            if after is not None:
                assert wait > 0
                plant.updated_reads += 1
            return {Q: plant.q.copy()}

        def check_cancelled(self):
            if plant.cancelled:
                raise InterruptedError("cancelled")

        def execute_path(self, path, *, deadline=None):
            self.check_cancelled()
            assert plant.clock < deadline
            plant.executions.append(path.copy())
            plant.q += plant.fraction * (path[-1] - plant.q)
            plant.clock += 0.1
            return len(path)

    class Planner:
        def plan(self, start, target):
            np.testing.assert_allclose(start, plant.q)
            plant.plans.append((start.copy(), target.copy()))
            plant.clock += plant.planning_delay
            if plant.collision:
                raise RuntimeError("cuRobo trajectory rejected: collision")
            if plant.cancel_during_plan:
                plant.cancelled = True

            def residual(q):
                actual = kin.fk(q)
                return np.r_[
                    target[:3, 3] - actual[:3, 3],
                    Rotation.from_matrix(target[:3, :3] @ actual[:3, :3].T).as_rotvec(),
                ]

            solution = least_squares(
                residual,
                start,
                bounds=(kin.limits[:, 0] + 0.02, kin.limits[:, 1] - 0.02),
                gtol=1e-12,
                ftol=1e-12,
                xtol=1e-12,
            )
            assert np.linalg.norm(residual(solution.x)) < 1e-6
            return np.vstack([start, solution.x])

    station = DroidWorkstation.__new__(DroidWorkstation)
    station.config = {
        "workspace": {
            "x_min": -2.0,
            "x_max": 2.0,
            "y_min": -2.0,
            "y_max": 2.0,
            "z_min": -2.0,
            "z_max": 2.0,
        }
    }
    station.kinematics = kin
    station.controller = Controller()
    station._motion_lock = threading.Lock()
    station._planner = Planner()
    return station, plant


@pytest.mark.parametrize(
    "method,delta",
    [("move_delta", [0.045, -0.015, 0.01]), ("rotate_delta", [0, 0, 0.22])],
)
def test_feedback_motion_uses_bounded_measured_corrections(
    feedback_station, method, delta
):
    station, plant = feedback_station
    target = station.kinematics.fk(plant.q)
    if method == "move_delta":
        target[:3, 3] += delta
    else:
        target[:3, :3] = Rotation.from_euler("xyz", delta).as_matrix() @ target[:3, :3]
    result = getattr(station, method)(delta)
    position, angle = pose_error(station.kinematics.fk(plant.q), target)
    assert result["ok"] and result["completion"] == "reached"
    assert position <= 0.005 and angle <= 0.04
    assert result["position_error_m"] == pytest.approx(position)
    assert result["rotation_error_rad"] == pytest.approx(angle)
    assert 1 < result["correction_iterations"] == len(plant.executions)
    assert plant.updated_reads == len(plant.executions)
    assert result["steps_used"] == sum(len(path) for path in plant.executions)
    for start, waypoint in plant.plans:
        measured = station.kinematics.fk(start)
        assert np.max(np.abs(waypoint[:3, 3] - measured[:3, 3])) <= 0.02 + 1e-9
        assert pose_error(measured, waypoint)[1] <= 0.1 + 1e-9


def test_nonmoving_robot_returns_failure_with_final_measured_error(feedback_station):
    station, plant = feedback_station
    plant.fraction = 0.0
    result = station.move_delta([0.02, 0, 0])
    assert result["ok"] is False
    assert result["completion"] == "iteration_limit"
    assert result["position_error_m"] == pytest.approx(0.02)
    assert 0 < result["correction_iterations"] <= 12


def test_slow_planning_cannot_dispatch_after_the_motion_budget(feedback_station):
    station, plant = feedback_station
    plant.planning_delay = 16.0
    result = station.move_delta([0.02, 0, 0])
    assert result["ok"] is False and result["completion"] == "timeout"
    assert result["position_error_m"] == pytest.approx(0.02)
    assert not plant.executions


@pytest.mark.parametrize("failure", ["cancel_during_plan", "collision"])
def test_rejected_correction_never_dispatches(feedback_station, failure):
    station, plant = feedback_station
    setattr(plant, failure, True)
    error = InterruptedError if failure == "cancel_during_plan" else RuntimeError
    with pytest.raises(error, match="cancelled|collision"):
        station.move_delta([0.02, 0, 0])
    assert not plant.executions


def test_target_already_within_tolerance_needs_no_ik_or_motion(feedback_station):
    station, plant = feedback_station
    result = station.move_delta([0.004, 0, 0])
    assert result["ok"] is True
    assert result["correction_iterations"] == result["steps_used"] == 0
    assert not plant.plans and not plant.executions


def test_final_measurement_overrides_an_earlier_arrival(feedback_station, monkeypatch):
    station, plant = feedback_station
    plant.fraction = 1.0
    read = station.controller.snapshot

    def drift_after_arrival(**kwargs):
        if plant.updated_reads and kwargs.get("after") is None:
            plant.q[0] += 0.05
        return read(**kwargs)

    monkeypatch.setattr(station.controller, "snapshot", drift_after_arrival)
    result = station.move_delta([0.02, 0, 0])
    assert result["ok"] is False
    assert result["completion"] == "not_reached"
    assert result["correction_iterations"] == 1

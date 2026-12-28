import concurrent.futures
import time

import numpy as np
import pytest

from c3po._protocol import ResetEpisode
from c3po.droid.controller import (
    DQ,
    GRIPPER,
    TARGET_GAIN,
    Q,
    joint_target_action,
    validate_chunk,
)


@pytest.mark.parametrize("fails", [False, True])
def test_joint_path_dispatch_and_tracking_failure(rig, fails):
    robot, controller = rig
    start = controller.snapshot()[Q]
    path = np.tile(start + (0.5 if fails else 0.01), (3, 1))
    if fails:
        with pytest.raises(RuntimeError, match="tracking error"):
            controller.execute_path(path)
        robot.wait_for_hold()
        assert all(np.allclose(data[DQ], 0) for _, data in robot.actions)
    else:
        assert controller.execute_path(path) == 3
        np.testing.assert_allclose(controller.snapshot()[Q], path[-1], atol=0.003)


def test_connect_is_read_only_and_chunks_are_paced_with_hold(rig):
    station, controller = rig
    time.sleep(0.1)
    assert station.actions == []
    assert not any(isinstance(m, ResetEpisode) for m in station.messages)
    actions = np.tile([0.1, -0.2, 0, 0, 0, 0, 0.3, 0.9], (4, 1))
    assert controller.execute_chunk(actions) == 4
    time.sleep(0.15)  # Simulated model inference gap.
    sent = station.actions
    assert len(sent) >= 6
    np.testing.assert_allclose([d[DQ] for _, d in sent[:4]], actions[:, :7])
    assert min(np.diff([t for t, _ in sent])) > 0.04
    assert all(np.allclose(d[DQ], 0) and d[GRIPPER] == [1.0] for _, d in sent[4:])


@pytest.mark.parametrize(
    "value",
    [
        np.zeros((8,)),
        np.zeros((1, 7)),
        np.zeros((0, 8)),
        np.zeros((257, 8)),
        np.full((2, 8), np.nan),
        np.full((2, 8), np.inf),
    ],
)
def test_invalid_chunk_never_arms(rig, value):
    station, controller = rig
    with pytest.raises(ValueError):
        controller.execute_chunk(value)
    time.sleep(0.08)
    assert not station.actions


def test_gripper_and_velocity_conventions():
    result = validate_chunk([[2, -2, 0, 0, 0, 0, 0, 0.5], [0, 0, 0, 0, 0, 0, 0, 0.51]])
    np.testing.assert_array_equal(result[:, 7], [0, 1])
    np.testing.assert_array_equal(result[0, :2], [1, -1])
    np.testing.assert_allclose(joint_target_action(TARGET_GAIN * 0.5, np.zeros(7)), 0.5)
    with pytest.raises(RuntimeError, match="tracking error"):
        joint_target_action(np.ones(7), np.zeros(7))


def test_joint_reference_feedback_and_preserved_gripper(rig):
    station, controller = rig
    start = controller.snapshot()[Q]
    target = start + np.array([0.02, 0, -0.03, 0, 0, 0, 0.02])
    controller.execute_path(np.linspace(start, target, 5))
    np.testing.assert_allclose(controller.snapshot()[Q], target, atol=0.01)
    assert all(d[GRIPPER] == [0.3] for _, d in station.actions)


def test_cancel_stops_chunk_and_latches_until_resume(rig):
    station, controller = rig
    with concurrent.futures.ThreadPoolExecutor(1) as pool:
        future = pool.submit(
            controller.execute_chunk, np.tile([0.01] * 7 + [1], (50, 1))
        )
        time.sleep(0.17)
        controller.cancel()
        with pytest.raises(InterruptedError):
            future.result(timeout=1)
    assert len(station.actions) < 10
    station.wait_for_hold()
    assert np.allclose(station.actions[-1][1][DQ], 0)
    with pytest.raises(InterruptedError):
        controller.execute_chunk(np.zeros((1, 8)))
    controller.resume()
    controller.execute_chunk(np.zeros((1, 8)))


def test_frozen_feedback_aborts_and_holds(rig):
    station, controller = rig
    station.frozen = True
    with pytest.raises(TimeoutError, match="stale"):
        controller.execute_chunk(np.tile([0.01] * 7 + [1], (40, 1)))
    station.wait_for_hold()
    assert np.allclose(station.actions[-1][1][DQ], 0)
    assert len(station.actions) < 15


def test_gripper_freshness_independent_from_joints(rig):
    station, controller = rig
    station.omit_gripper = True
    time.sleep(0.4)
    with pytest.raises(TimeoutError, match="gripper"):
        controller.snapshot()


def test_reference_dispatch_ends_without_settlement_gate(rig):
    station, controller = rig
    station.follow = False
    start = controller.snapshot()[Q]
    target = start + 0.03
    assert controller.execute_path(np.tile(target, (4, 1))) == 4
    station.wait_for_hold()
    assert np.allclose(station.actions[-1][1][DQ], 0)
    np.testing.assert_allclose(controller.snapshot()[Q], start)


def test_snapshot_after_requires_new_state_even_when_cached_state_is_fresh(rig):
    station, controller = rig
    station.frozen = True
    time.sleep(0.05)  # Drain any observation already in transit.
    after = time.monotonic()
    controller.snapshot()
    with pytest.raises(TimeoutError, match="not yet updated"):
        controller.snapshot(after=after, wait=0.05)
    station.q[0] += 0.01
    station.frozen = False
    measured = controller.snapshot(after=after, wait=0.35)
    np.testing.assert_allclose(measured[Q], station.q)
    assert not station.actions


@pytest.mark.parametrize("seconds", [-0.1, 0.2])
def test_joint_path_deadline_stops_references_and_holds(rig, seconds):
    station, controller = rig
    start = controller.snapshot()[Q]
    path = np.linspace(start, start + 0.1, 40)
    before = time.monotonic()
    sent = controller.execute_path(path, deadline=before + seconds)
    assert time.monotonic() - before < 0.6
    assert 0 <= sent < len(path)
    if seconds < 0:
        assert sent == 0
    else:
        assert sent > 0
    station.wait_for_hold()
    assert np.allclose(station.actions[-1][1][DQ], 0)


def test_transport_queue_receipt_time_is_not_ingestion_time(rig):
    _, controller = rig
    from c3po._buffer import ObservationBuffer

    buffer = ObservationBuffer()
    past = time.monotonic() - 5
    buffer.update(Q, np.ones(7), received_at=past)
    assert buffer.timestamps()[Q] == past
    assert time.monotonic() - controller.robot.observation_timestamps[Q] < 0.2


def test_slow_dispatch_aborts_without_catchup(rig, monkeypatch):
    station, controller = rig
    send = controller.robot.send_action
    first = True

    def slow_send(action):
        nonlocal first
        send(action)
        if first:
            first = False
            time.sleep(0.18)

    monkeypatch.setattr(controller.robot, "send_action", slow_send)
    with pytest.raises(TimeoutError, match="dispatch deadline"):
        controller.execute_chunk(np.tile([0.01] * 7 + [1.0], (20, 1)))
    station.wait_for_hold()
    assert sum(np.any(data[DQ]) for _, data in station.actions) == 1


def test_workspace_guard_rejects_before_nonzero_command(rig):
    station, controller = rig

    def rejected(observation, action):
        raise ValueError("outside workspace")

    controller.check_action = rejected
    with pytest.raises(ValueError, match="workspace"):
        controller.execute_chunk(np.tile([0.1] * 7 + [1.0], (2, 1)))
    station.wait_for_hold()
    assert all(np.allclose(data[DQ], 0) for _, data in station.actions)
    assert Q in controller.snapshot()
    controller.check_action = None
    assert controller.execute_chunk(np.zeros((1, 8))) == 1


def test_first_motion_preserves_latest_passive_gripper_measurement(rig):
    station, controller = rig
    station.g = 0.75
    time.sleep(0.05)
    controller.execute_path(controller.snapshot()[Q][None])
    station.wait_for_hold()
    assert station.actions
    assert all(data[GRIPPER] == [0.75] for _, data in station.actions)


def test_failed_sender_preserves_state_and_reports_its_cause(rig, monkeypatch):
    _, controller = rig

    def failed(action):
        raise OSError("send channel unavailable")

    monkeypatch.setattr(controller.robot, "send_action", failed)
    with pytest.raises(OSError, match="send channel unavailable"):
        controller.execute_chunk(np.zeros((1, 8)))
    controller._threads[1].join(timeout=1)
    assert Q in controller.snapshot()
    with pytest.raises(RuntimeError, match="command stream failed.*send channel"):
        controller.execute_chunk(np.zeros((1, 8)))

import time
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from c3po.droid.configure import handeye_document
from c3po.droid.geometry import PandaKinematics, pose7, pose_error, retime
from c3po.droid.observation import StereoObservation, stereo_depth
from c3po.droid.policy import OpenPIDroidPolicy, pack, policy_observation, unpack
from c3po.stereo import StereoPair

from .conftest import websocket_server


def test_openpi_wire_roundtrip_and_rgb_semantics():
    wrist = np.full((30, 60, 3), [255, 0, 0], np.uint8)
    obs = policy_observation(
        exterior=wrist,
        wrist=wrist,
        joints=np.arange(7) / 10,
        gripper=[0.3],
        prompt="pick up the cup",
    )
    np.testing.assert_array_equal(
        obs["observation/wrist_image_left"][112, 112], [255, 0, 0]
    )
    assert obs["observation/wrist_image_left"].shape == (224, 224, 3)
    np.testing.assert_array_equal(obs["observation/wrist_image_left"][0], 0)
    decoded = unpack(pack(obs))
    np.testing.assert_allclose(decoded["observation/joint_position"], np.arange(7) / 10)
    assert decoded["prompt"] == "pick up the cup"
    with pytest.raises(ValueError, match="gripper"):
        policy_observation(
            exterior=wrist, wrist=wrist, joints=np.zeros(7), gripper=[-1], prompt="x"
        )


def test_real_openpi_websocket_handshake_and_variable_chunk_length():
    raw_actions = np.ones((13, 8), np.float32) * 0.6
    raw_actions[0, :2] = [1.2, -1.2]

    def handler(ws):
        ws.send(pack({"test_model": True}))
        assert unpack(ws.recv())["prompt"] == "test"
        ws.send(pack({"actions": raw_actions}))

    with websocket_server(handler) as endpoint:
        policy = OpenPIDroidPolicy(endpoint, timeout=1)
        try:
            assert policy.metadata == {"test_model": True}
            actions = policy.infer({"prompt": "test"})
            assert actions.shape == (13, 8)
            np.testing.assert_array_equal(actions, raw_actions)
        finally:
            policy.close()


def test_model_text_failure_surfaces():
    def handler(ws):
        ws.send(pack({}))
        ws.recv()
        ws.send("inference failed")

    with websocket_server(handler) as endpoint:
        policy = OpenPIDroidPolicy(endpoint)
        with pytest.raises(RuntimeError, match="inference failed"):
            policy.infer({})
        policy.close()


def test_model_timeout_does_not_replay_late_response():
    import time

    import websocket

    def handler(ws):
        ws.send(pack({}))
        ws.recv()
        time.sleep(0.3)

    with websocket_server(handler) as endpoint:
        policy = OpenPIDroidPolicy(endpoint, timeout=0.1)
        with pytest.raises(websocket.WebSocketTimeoutException):
            policy.infer({})
        assert not policy._ws.connected


def test_fk_tcp_and_handeye_composition(panda_urdf):
    offset = np.eye(4)
    offset[2, 3] = 0.174
    model = PandaKinematics(panda_urdf, offset)
    flange = model.fk(np.zeros(7), tcp=False)
    np.testing.assert_allclose(flange[:3, 3], [0.088, 0, 0.926], atol=1e-8)
    np.testing.assert_allclose(
        model.fk(np.zeros(7))[:3, 3], [0.088, 0, 0.752], atol=1e-8
    )
    flange_camera = np.eye(4)
    flange_camera[:3, :3] = Rotation.from_euler("xyz", [0.1, 0.2, 0.3]).as_matrix()
    flange_camera[:3, 3] = [-0.075, 0.034, 0.017]
    tcp_camera = np.linalg.inv(offset) @ flange_camera
    np.testing.assert_allclose(
        model.fk(np.zeros(7)) @ tcp_camera, flange @ flange_camera
    )
    data = handeye_document(tcp_camera, parent="tcp", serial="123", eye_on_hand=True)
    np.testing.assert_allclose(list(data["transformation"].values()), pose7(tcp_camera))
    assert pose_error(model.fk(np.zeros(7)), model.fk(np.zeros(7))) == (0, 0)


def test_retimed_path_stays_on_route_and_respects_limits():
    path = np.array([[0] * 7, [0.1, -0.2, 0.1, 0, 0, 0, 0], [0.2, 0, 0.2, 0, 0, 0, 0]])
    actual = retime(path)
    np.testing.assert_allclose(actual[[0, -1]], path[[0, -1]])
    velocity = np.diff(np.vstack([actual[0], actual, actual[-1]]), axis=0) * 15
    assert abs(velocity).max() <= 0.25 + 1e-6
    assert abs(np.diff(velocity, axis=0) * 15).max() <= 0.5 + 1e-6
    assert actual[:, 1].min() >= -0.2


def test_stereo_metric_depth_offset_and_mask():
    k = np.array([[100, 0, 20], [0, 100, 10], [0, 0, 1.0]])
    kr = k.copy()
    kr[0, 2] = 19
    pair = SimpleNamespace(
        left_rgb=np.zeros((20, 40, 3), np.uint8),
        right_rgb=np.zeros((20, 40, 3), np.uint8),
        calibration={
            "left_K": k,
            "right_K": kr,
            "baseline_m": 0.1,
            "height": 20,
            "width": 40,
        },
    )
    mask = np.zeros((20, 40), bool)
    mask[3, 25] = True
    depth, _ = stereo_depth(pair, np.full((20, 40), 11), mask=mask)
    assert depth[10, 25] == pytest.approx(1.0)
    assert depth[3, 25] == 0
    assert depth[10, 0] == 0  # No right-image correspondence.


@pytest.fixture
def stereo_observer(monkeypatch):
    pytest.importorskip("robot_tools")

    class Camera:
        def __init__(self):
            self.sequence = 0
            self.after = {}
            self.age = 0.0
            self.serial = "123"

        def get_stereo_pair(self, name, *, timeout, max_age, after):
            assert after == self.after.get(name)
            self.sequence += 1
            capture_id = f"session:{self.sequence}"
            self.after[name] = capture_id
            rgb = np.full((8, 16, 3), self.sequence, np.uint8)
            return StereoPair(
                left_rgb=rgb,
                right_rgb=rgb.copy(),
                capture={"capture_id": capture_id},
                calibration={
                    "serial_number": self.serial,
                    "left_K": [[100, 0, 8], [0, 100, 4], [0, 0, 1]],
                    "right_K": [[100, 0, 8], [0, 100, 4], [0, 0, 1]],
                    "baseline_m": 0.1,
                    "height": 8,
                    "width": 16,
                },
                received_monotonic=time.monotonic() - self.age,
            )

    class DepthService:
        def __init__(self):
            self.frames = []
            self.unavailable = False
            self.closed = False

        def reconstruct(self, left, right):
            if self.unavailable:
                raise ConnectionError("FastFS unavailable")
            self.frames.append(left.copy())
            return SimpleNamespace(disparity=np.full(left.shape[:2], 2, np.float32))

        def close(self):
            self.closed = True

    camera, depth = Camera(), DepthService()
    monkeypatch.setattr(
        "robot_tools.services.fastfs.FastFSClient", lambda **kwargs: depth
    )
    observer = StereoObservation(
        camera,
        {role: {"name": role, "serial": "123"} for role in ("wrist", "exterior")},
        {"host": "127.0.0.1", "port": 1},
    )
    try:
        yield observer, camera, depth
    finally:
        observer.close()
        assert depth.closed


def test_rgb_capture_skips_fastfs_and_depth_capture_uses_the_current_pair(
    stereo_observer,
):
    observer, _, depth = stereo_observer
    first = observer.capture()
    assert len(depth.frames) == 2
    for role in first:
        assert first[role]["depth_m"][4, 8] == pytest.approx(5.0)

    depth.unavailable = True
    rgb = observer.capture(include_depth=False)
    assert len(depth.frames) == 2
    for role in rgb:
        assert "depth_m" not in rgb[role]
        assert rgb[role]["capture"] != first[role]["capture"]
        assert not np.array_equal(rgb[role]["rgb"], first[role]["rgb"])
    with pytest.raises(ConnectionError, match="FastFS unavailable"):
        observer.capture()

    depth.unavailable = False
    latest = observer.capture()
    assert len(depth.frames) == 4
    for role, frame in zip(latest, depth.frames[-2:]):
        np.testing.assert_array_equal(latest[role]["rgb"], frame)
        assert latest[role]["capture"] != rgb[role]["capture"]
        assert latest[role]["depth_m"][4, 8] == pytest.approx(5.0)


@pytest.mark.parametrize("include_depth", [True, False])
def test_camera_identity_check_applies_with_or_without_depth(
    stereo_observer, include_depth
):
    observer, camera, depth = stereo_observer
    camera.serial = "different-camera"
    with pytest.raises(ValueError, match="Camera identity"):
        observer.capture(include_depth=include_depth)
    assert not depth.frames


def test_rgb_capture_rejects_stale_frames(stereo_observer):
    observer, camera, depth = stereo_observer
    camera.age = 3.0
    with pytest.raises(TimeoutError, match="older than 2 s"):
        observer.capture(include_depth=False)
    assert not depth.frames

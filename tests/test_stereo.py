import json
import struct
import time
import pytest
import numpy as np
from c3po.stereo import StereoStream, decode_stereo_pair
from c3po.exceptions import RobotDisconnectedError


def packet(sequence=1, session="s", camera="wrist_zed", **changes):
    c = dict(
        schema_version=1,
        width=2,
        height=2,
        session_id=session,
        sequence=sequence,
        capture_id=f"{session}:{sequence}",
        calibration_id=session + ":cal",
        timestamp_ns=1,
        timestamp_clock_domain="zed_sdk_image_unix_epoch_ns",
        rectified=True,
        color_order="RGB",
        left_stream=camera,
        right_stream=camera + "_right",
    )
    k = dict(
        schema_version=1,
        width=2,
        height=2,
        session_id=session,
        calibration_id=session + ":cal",
        left_K=np.eye(3).tolist(),
        right_K=np.eye(3).tolist(),
        baseline_m=0.06,
        rectified=True,
        color_order="RGB",
    )
    c.update(changes)
    meta = json.dumps(dict(capture=c, calibration=k)).encode()
    return b"R2ST\x01" + struct.pack(">I", len(meta)) + meta + bytes(range(24))


def test_atomic_decode_and_immutable_arrays():
    pair = decode_stereo_pair(packet(), "wrist_zed")
    assert pair.left_rgb.ravel().tolist() == list(range(12))
    assert pair.right_rgb.ravel().tolist() == list(range(12, 24))
    with pytest.raises(ValueError):
        pair.left_rgb[0, 0, 0] = 100


@pytest.mark.parametrize(
    "payload",
    [
        b"bad",
        packet()[:-1],
        packet(calibration_id="wrong"),
        packet(width=-1),
        packet(color_order="BGR"),
    ],
)
def test_invalid_payload(payload):
    with pytest.raises(ValueError):
        decode_stereo_pair(payload, "wrist_zed")


def test_latest_pair_errors_sessions_and_copy():
    stream = StereoStream()
    stream._on_message(None, packet(2))
    stream._on_message(None, packet(1))
    pair = stream.get_pair(timeout=0)
    assert pair.capture_id == "s:2"
    pair.calibration["baseline_m"] = 9
    assert stream.get_pair(timeout=0).calibration["baseline_m"] == 0.06
    with pytest.raises(RobotDisconnectedError):
        stream.get_pair(timeout=0, after="s:2")
    stream._invalidate("disconnected")
    with pytest.raises(RobotDisconnectedError):
        stream.get_pair(timeout=0)
    stream._on_message(None, packet(1, session="new"))
    assert stream.get_pair(timeout=0).capture_id == "new:1"
    stream._on_message(None, '{"type":"stereo_unavailable","message":"no capture"}')
    with pytest.raises(RobotDisconnectedError, match="no capture"):
        stream.get_pair(timeout=0)
    stream._on_message(None, packet(2, session="new"))
    time.sleep(0.01)
    with pytest.raises(RobotDisconnectedError):
        stream.get_pair(timeout=0, max_age=0.001)
    stream.close()
    with pytest.raises(RobotDisconnectedError, match="closed"):
        stream.get_pair(timeout=0)


def test_scene_camera_supported():
    stream = StereoStream("scene_zed")
    stream._on_message(None, packet(camera="scene_zed"))
    assert stream.get_pair(timeout=0).capture["left_stream"] == "scene_zed"

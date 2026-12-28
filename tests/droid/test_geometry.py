from types import SimpleNamespace

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from c3po.droid.configure import handeye_document
from c3po.droid.geometry import PandaKinematics, pose7, pose_error, retime
from c3po.droid.observation import stereo_depth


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

"""Calibrated rectified stereo capture with optional metric FastFS depth."""

from __future__ import annotations

import threading
import time
from pathlib import Path

import numpy as np
from PIL import Image


def stereo_depth(pair, disparity, *, mask=None) -> tuple[np.ndarray, np.ndarray]:
    """Convert rectified disparity to metres with the left/right principal offset."""
    calibration = pair.calibration
    k = np.asarray(calibration["left_K"], float)
    right_k = np.asarray(calibration["right_K"], float)
    baseline = float(calibration["baseline_m"])
    if (
        k.shape != (3, 3)
        or right_k.shape != (3, 3)
        or not np.isfinite([k, right_k]).all()
        or not np.allclose(k[:2, :2], right_k[:2, :2])
        or not np.isclose(k[1, 2], right_k[1, 2])
        or not np.isfinite(baseline)
        or baseline <= 0
        or k[0, 0] <= 0
        or k[1, 1] <= 0
    ):
        raise ValueError("Invalid rectified stereo intrinsics/baseline")
    rgb = pair.left_rgb
    expected = (calibration["height"], calibration["width"], 3)
    if rgb.shape != expected or pair.right_rgb.shape != expected:
        raise ValueError("Stereo RGB resolution differs from calibration")
    disparity = np.asarray(disparity, np.float32)
    if disparity.shape != rgb.shape[:2]:
        raise ValueError("FastFS must preserve calibrated image resolution")
    denominator = disparity - (k[0, 2] - right_k[0, 2])
    correspondence = np.arange(rgb.shape[1])[None, :] - disparity
    valid = (
        np.isfinite(disparity)
        & (disparity > 0)
        & (denominator > 1e-6)
        & (correspondence >= 0)
        & (correspondence < rgb.shape[1])
    )
    depth = np.zeros(disparity.shape, np.float32)
    depth[valid] = k[0, 0] * baseline / denominator[valid]
    depth[~np.isfinite(depth)] = 0
    if mask is not None:
        if mask.dtype != np.bool_ or mask.shape != depth.shape:
            raise ValueError(
                "Gripper exclusion mask must match the native stereo resolution"
            )
        depth[mask] = 0
    if not np.any(depth > 0):
        raise ValueError("FastFS returned no valid metric depth")
    return depth, k


class StereoObservation:
    """Read stereo channels; never issue robot commands or substitute SDK depth."""

    def __init__(self, robot, cameras: dict, fastfs: dict):
        from robot_tools.services.fastfs import FastFSClient

        self.robot, self.cameras = robot, cameras
        self._lock = threading.Lock()
        self._after = {}
        self._masks = {}
        for role, settings in cameras.items():
            path = settings.get("mask")
            if path:
                pixels = np.asarray(Image.open(Path(path).expanduser()))
                if (
                    pixels.ndim != 2
                    or pixels.dtype != np.uint8
                    or not np.isin(pixels, [0, 255]).all()
                ):
                    raise ValueError("Expected a binary grayscale exclusion mask")
                self._masks[role] = pixels == 255
        self.client = FastFSClient(
            host=fastfs["host"], port=fastfs["port"], timeout_ms=10000, wait=False
        )

    def capture(self, *, include_depth: bool = True) -> dict:
        """Capture fresh left RGB views; reconstruct aligned depth when requested."""
        with self._lock:
            result = {}
            for role, config in self.cameras.items():
                pair = self.robot.get_stereo_pair(
                    config["name"],
                    timeout=5.0,
                    max_age=0.5,
                    after=self._after.get(role),
                )
                self._after[role] = pair.capture_id
                if str(pair.calibration["serial_number"]) != str(config["serial"]):
                    raise ValueError(
                        f"Camera identity differs from calibration for {role}"
                    )
                result[role] = {
                    "rgb": pair.left_rgb,
                    "K": np.asarray(pair.calibration["left_K"], float),
                    "received_at": pair.received_monotonic,
                    "capture": pair.capture,
                    "calibration": pair.calibration,
                }
                if include_depth:
                    depth, k = stereo_depth(
                        pair,
                        self.client.reconstruct(
                            pair.left_rgb, pair.right_rgb
                        ).disparity,
                        mask=self._masks.get(role),
                    )
                    result[role].update(depth_m=depth, K=k)
            if any(
                time.monotonic() - view["received_at"] > 2.0 for view in result.values()
            ):
                raise TimeoutError(
                    "Stereo capture returned observations older than 2 s"
                )
            return result

    def close(self) -> None:
        """Release the inference client; Robot owns its stereo stream connections."""
        self.client.close()

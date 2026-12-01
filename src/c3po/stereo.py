"""Read-only atomic stereo streaming using the existing WebSocket callback pattern."""

from __future__ import annotations

import json
import struct
import threading
import time
from copy import deepcopy
from dataclasses import dataclass
from urllib.parse import quote

import numpy as np
import websocket

from c3po.exceptions import RobotDisconnectedError


@dataclass(frozen=True)
class StereoPair:
    left_rgb: np.ndarray
    right_rgb: np.ndarray
    capture: dict
    calibration: dict
    received_monotonic: float

    @property
    def capture_id(self):
        return self.capture["capture_id"]

    @property
    def timestamp_ns(self):
        return self.capture["timestamp_ns"]


def decode_stereo_pair(payload: bytes, camera: str) -> StereoPair:
    """Decode R2ST v1; arrays retain an immutable bytes owner."""
    if (
        not isinstance(payload, bytes)
        or not 9 <= len(payload) <= 64 * 1024 * 1024
        or payload[:5] != b"R2ST\x01"
    ):
        raise ValueError("Invalid stereo envelope")
    size = struct.unpack(">I", payload[5:9])[0]
    if size > 1024 * 1024 or 9 + size > len(payload):
        raise ValueError("Invalid stereo metadata length")
    meta = json.loads(payload[9 : 9 + size])
    c, k = meta["capture"], meta["calibration"]
    w, h = c["width"], c["height"]
    if (
        type(w) is not int
        or type(h) is not int
        or min(w, h) <= 0
        or len(payload) != 9 + size + 2 * w * h * 3
    ):
        raise ValueError("Invalid stereo dimensions/payload")
    if (
        c["schema_version"] != 1
        or k["schema_version"] != 1
        or c["left_stream"] != camera
        or c["right_stream"] != camera + "_right"
        or not c["session_id"]
        or c["session_id"] != k["session_id"]
        or c["calibration_id"] != k["calibration_id"]
        or (w, h) != (k["width"], k["height"])
        or c["rectified"] is not True
        or k["rectified"] is not True
        or c["color_order"] != "RGB"
        or k["color_order"] != "RGB"
        or type(c["sequence"]) is not int
        or c["sequence"] < 0
        or c["capture_id"] != f"{c['session_id']}:{c['sequence']}"
        or type(c["timestamp_ns"]) is not int
        or c["timestamp_ns"] <= 0
        or not c["timestamp_clock_domain"]
    ):
        raise ValueError("Inconsistent stereo metadata")
    for key in ("left_K", "right_K"):
        K = np.asarray(k[key], dtype=float)
        if (
            K.shape != (3, 3)
            or not np.isfinite(K).all()
            or min(K[0, 0], K[1, 1]) <= 0
            or not np.allclose(K[2], [0, 0, 1])
        ):
            raise ValueError("Invalid stereo intrinsics")
    if not np.isfinite(float(k["baseline_m"])) or float(k["baseline_m"]) <= 0:
        raise ValueError("Invalid stereo baseline")
    data = np.frombuffer(payload, np.uint8, offset=9 + size)
    n = w * h * 3
    return StereoPair(
        data[:n].reshape(h, w, 3), data[n:].reshape(h, w, 3), c, k, time.monotonic()
    )


class StereoStream:
    """Background latest-pair receiver. No control handshake or robot commands.

    Automatically reconnects; disconnect/error clears the pair. max_age bounds
    local time since receipt, not exposure age across unsynchronized host clocks.
    """

    def __init__(self, camera="wrist_zed", *, host="10.42.0.1", port=9090):
        self.camera = camera
        self.url = f"ws://{host}:{port}/stereo/{quote(camera, safe='')}"
        self._condition = threading.Condition()
        self._pair = None
        self._error = None
        self._last = None
        self._stop = threading.Event()
        self._thread = None
        self._ws = None

    def connect(self):
        if self._thread is not None:
            return self
        self._stop.clear()
        self._thread = threading.Thread(
            target=self._run, daemon=True, name="c3po-stereo-" + self.camera
        )
        self._thread.start()
        return self

    def _invalidate(self, error):
        with self._condition:
            self._pair = None
            self._error = str(error)
            self._condition.notify_all()

    def _on_message(self, ws, raw):
        try:
            if isinstance(raw, str):
                message = json.loads(raw)
                raise ValueError(message.get("message", "Stereo unavailable"))
            pair = decode_stereo_pair(raw, self.camera)
            identity = (pair.capture["session_id"], pair.capture["sequence"])
            with self._condition:
                if (
                    self._last
                    and identity[0] == self._last[0]
                    and identity[1] <= self._last[1]
                ):
                    return
                self._last = identity
                self._pair = pair
                self._error = None
                self._condition.notify_all()
        except Exception as exc:
            self._invalidate(exc)

    def _run(self):
        while not self._stop.is_set():
            self._ws = websocket.WebSocketApp(
                self.url,
                on_message=self._on_message,
                on_error=lambda ws, e: self._invalidate(e),
                on_close=lambda ws, *args: self._invalidate("Stereo connection closed"),
            )
            if self._stop.is_set():
                break
            self._ws.run_forever()
            self._invalidate("Stereo connection closed")
            self._stop.wait(0.5)

    def get_pair(self, *, timeout=5.0, max_age=0.5, after=None):
        if timeout < 0 or max_age <= 0:
            raise ValueError("timeout must be nonnegative; max_age must be positive")
        deadline = time.monotonic() + timeout
        with self._condition:
            while True:
                if self._stop.is_set():
                    raise RobotDisconnectedError("Stereo stream closed")
                pair = self._pair
                if (
                    pair
                    and pair.capture_id != after
                    and time.monotonic() - pair.received_monotonic <= max_age
                ):
                    # Metadata copies prevent callers from mutating the buffered pair.
                    return StereoPair(
                        pair.left_rgb,
                        pair.right_rgb,
                        deepcopy(pair.capture),
                        deepcopy(pair.calibration),
                        pair.received_monotonic,
                    )
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise RobotDisconnectedError(
                        self._error or "Timed out waiting for a fresh stereo pair"
                    )
                self._condition.wait(remaining)

    def close(self):
        self._stop.set()
        self._invalidate("Stereo stream closed")
        if self._ws is not None:
            self._ws.close()
        if self._thread is not None:
            self._thread.join(timeout=5)
            if self._thread.is_alive():
                raise RobotDisconnectedError(
                    "Stereo receiver did not stop within 5 seconds"
                )
            self._thread = None

    def __enter__(self):
        return self.connect()

    def __exit__(self, *args):
        self.close()

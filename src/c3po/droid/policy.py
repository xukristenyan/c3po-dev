"""Bounded official OpenPI WebSocket transport and pi05_droid observation contract."""

from __future__ import annotations

import threading
from collections import deque
from urllib.parse import urlparse

import msgpack
import numpy as np
import websocket
from PIL import Image

from .controller import check_chunk, finite_array


def _pack_array(value):
    if isinstance(value, np.ndarray) and value.dtype.kind in "biuf":
        return {
            b"__ndarray__": True,
            b"data": value.tobytes(),
            b"dtype": value.dtype.str,
            b"shape": value.shape,
        }
    if isinstance(value, np.generic) and value.dtype.kind in "biuf":
        return {
            b"__npgeneric__": True,
            b"data": value.item(),
            b"dtype": value.dtype.str,
        }
    raise TypeError(f"Unsupported OpenPI value: {type(value).__name__}")


def _unpack_array(value):
    if b"__ndarray__" in value or b"__npgeneric__" in value:
        dtype = np.dtype(value[b"dtype"])
        if dtype.kind not in "biuf":
            raise ValueError(f"Unsupported OpenPI array dtype: {dtype}")
        if b"__ndarray__" in value:
            return np.frombuffer(value[b"data"], dtype=dtype).reshape(value[b"shape"])
        return dtype.type(value[b"data"])
    return value


def pack(payload: dict) -> bytes:
    """Encode the OpenPI msgpack_numpy wire format without pickle support."""
    return msgpack.packb(payload, default=_pack_array)


def unpack(payload: bytes) -> dict:
    """Decode one OpenPI response with plain numeric NumPy arrays."""
    result = msgpack.unpackb(payload, object_hook=_unpack_array)
    if not isinstance(result, dict):
        raise ValueError("OpenPI response must be a mapping")
    return result


def resize_rgb(image) -> np.ndarray:
    """Match the official 224x224 RGB bilinear resize with centered zero padding."""
    array = np.asarray(image)
    if (
        array.dtype != np.uint8
        or array.ndim != 3
        or array.shape[2] != 3
        or 0 in array.shape
    ):
        raise ValueError("Policy images must be nonempty HWC uint8 RGB")
    height, width = array.shape[:2]
    ratio = max(height / 224, width / 224)
    size = (max(1, int(width / ratio)), max(1, int(height / ratio)))
    resized = Image.fromarray(array).resize(size, Image.Resampling.BILINEAR)
    padded = Image.new("RGB", (224, 224))
    padded.paste(resized, ((224 - size[0]) // 2, (224 - size[1]) // 2))
    return np.asarray(padded)


def policy_observation(*, exterior, wrist, joints, gripper, prompt: str) -> dict:
    """Build official pi05_droid input; q is radians and gripper is 0=open, 1=closed."""
    if not isinstance(prompt, str) or not prompt.strip():
        raise ValueError("Policy prompt must be a nonempty string")
    grip = finite_array(gripper, (1,), "gripper").astype(np.float32)
    if not 0 <= grip[0] <= 1:
        raise ValueError("Policy gripper must be within [0,1]")
    return {
        "observation/exterior_image_1_left": resize_rgb(exterior),
        "observation/wrist_image_left": resize_rgb(wrist),
        "observation/joint_position": finite_array(joints, (7,), "joints").astype(
            np.float32
        ),
        "observation/gripper_position": grip,
        "prompt": prompt,
    }


class OpenPIDroidPolicy:
    """Own a bounded OpenPI connection, with no reconnect or prediction replay.

    A single background reader handles heartbeats even between predictions.
    The configured server must load official pi05_droid. Generic OpenPI metadata
    does not attest checkpoint identity. Weights and normalization stay there.
    """

    def __init__(self, endpoint: str, *, timeout: float = 30.0):
        parsed = urlparse(endpoint)
        if parsed.scheme not in {"ws", "wss"} or not parsed.hostname:
            raise ValueError("OpenPI endpoint must be ws:// or wss://")
        if not np.isfinite(timeout) or timeout <= 0:
            raise ValueError("OpenPI timeout must be positive")
        self._lock = threading.Lock()
        self._condition = threading.Condition()
        self._responses: deque[bytes] = deque()
        self._error: Exception | None = None
        self._closed = False
        self._timeout = timeout
        self._ws = websocket.create_connection(
            endpoint, timeout=timeout, enable_multithread=True
        )
        self._reader = threading.Thread(
            target=self._read, name="c3po-openpi-receive", daemon=True
        )
        self._reader.start()
        try:
            self.metadata = self._receive()
        except BaseException:
            self.close()
            raise

    def _read(self) -> None:
        """Own socket reads and let websocket-client answer Ping frames."""
        try:
            while True:
                with self._condition:
                    if self._closed:
                        return
                try:
                    opcode, frame = self._ws.recv_data_frame(control_frame=True)
                except websocket.WebSocketTimeoutException:
                    # Idle socket timeouts are independent of inference deadlines.
                    continue
                if opcode == websocket.ABNF.OPCODE_BINARY:
                    with self._condition:
                        self._responses.append(frame.data)
                        self._condition.notify_all()
                elif opcode == websocket.ABNF.OPCODE_TEXT:
                    message = frame.data.decode("utf-8")
                    raise RuntimeError(f"OpenPI returned a text error: {message}")
                elif opcode == websocket.ABNF.OPCODE_CLOSE:
                    code = int.from_bytes(frame.data[:2], "big") if frame.data else 1005
                    reason = frame.data[2:].decode("utf-8", errors="replace")
                    raise websocket.WebSocketConnectionClosedException(
                        f"OpenPI connection closed: code={code}, reason={reason or 'not provided'}"
                    )
        except Exception as error:
            with self._condition:
                self._error = error
                self._condition.notify_all()
        finally:
            self._ws.shutdown()

    def _raise_if_closed(self) -> None:
        if self._error is not None:
            raise self._error
        if self._closed:
            raise websocket.WebSocketConnectionClosedException(
                "OpenPI client connection is closed"
            )

    def _receive(self) -> dict:
        with self._condition:
            if not self._condition.wait_for(
                lambda: self._responses or self._error is not None or self._closed,
                timeout=self._timeout,
            ):
                raise websocket.WebSocketTimeoutException(
                    f"OpenPI response timed out after {self._timeout:g}s"
                )
            if self._responses:
                message = self._responses.popleft()
            else:
                self._raise_if_closed()
        return unpack(message)

    def infer(self, observation: dict) -> np.ndarray:
        """Return unchanged [T,8] model values; execution owns DROID postprocessing."""
        with self._lock:
            try:
                with self._condition:
                    self._raise_if_closed()
                self._ws.send_binary(pack(observation))
                return check_chunk(self._receive()["actions"])
            except BaseException:
                self.close()
                raise

    def close(self) -> None:
        """Close the client connection without stopping the borrowed model server."""
        with self._condition:
            self._closed = True
            self._condition.notify_all()
        # close() also reads from the socket; abort instead so reads have one owner.
        self._ws.abort()
        self._reader.join(timeout=2.0)

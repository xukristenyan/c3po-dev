"""Loopback-only DROID rig; no real endpoints are accepted by these fixtures."""

import threading
import time
from contextlib import contextmanager

import numpy as np
import pytest

pytest.importorskip("scipy")
pytest.importorskip("msgpack")
from websockets.sync.server import serve

from c3po import Robot
from c3po._protocol import (
    Action,
    Configure,
    DescribeRequest,
    DescribeResponse,
    Observation,
    decode_json_message,
    encode_json_message,
)
from c3po.droid.controller import (
    DQ,
    GRIPPER,
    JOINT_NAMES,
    TARGET_GAIN,
    DroidController,
    Q,
)


@contextmanager
def websocket_server(handler):
    with serve(handler, "127.0.0.1", 0, compression=None) as server:
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            yield f"ws://127.0.0.1:{server.socket.getsockname()[1]}"
        finally:
            server.shutdown()
            thread.join(2.0)


class Rig:
    def __init__(self):
        self.q = np.array([0.0, -0.6, 0.0, -2.5, 0.0, 1.9, 0.0])
        self.g = 0.3
        self.actions = []
        self.messages = []
        self.frozen = False
        self.follow = True
        self.omit_gripper = False

    def wait_for_hold(self):
        deadline = time.monotonic() + 0.5
        while time.monotonic() < deadline:
            if self.actions and np.allclose(self.actions[-1][1][DQ], 0):
                return
            time.sleep(0.005)
        raise AssertionError("Fake r2d2 never received the final zero arm command")

    def handler(self, ws):
        stopped = threading.Event()
        stream = None
        manifest = {
            "api_version": "1.0",
            "station_model": "droid",
            "control_rate": 15.0,
            "arms": [
                {
                    "name": "follower",
                    "joint_names": JOINT_NAMES,
                    "joint_count": 7,
                    "command_mode": "joint_velocity",
                    "gripper": {"key": "gripper_position"},
                }
            ],
            "cameras": [],
            "controllers": [],
        }

        def send_states():
            while not stopped.wait(1 / 60):
                if self.frozen:
                    continue
                data = {Q: self.q.tolist(), DQ: [0.0] * 7}
                if not self.omit_gripper:
                    data[GRIPPER] = [self.g]
                try:
                    ws.send(encode_json_message(Observation(data=data)))
                except Exception:
                    return

        try:
            for raw in ws:
                message = decode_json_message(raw)
                self.messages.append(message)
                if isinstance(message, DescribeRequest):
                    ws.send(encode_json_message(DescribeResponse(manifest=manifest)))
                elif isinstance(message, Configure) and stream is None:
                    stream = threading.Thread(target=send_states, daemon=True)
                    stream.start()
                elif isinstance(message, Action):
                    self.actions.append((time.monotonic(), message.data))
                    if self.follow:
                        self.q += TARGET_GAIN * np.asarray(message.data[DQ])
                        self.g = message.data[GRIPPER][0]
        finally:
            stopped.set()
            if stream:
                stream.join(1.0)


@pytest.fixture
def rig():
    rig = Rig()
    with websocket_server(rig.handler) as url:
        robot = Robot(host="127.0.0.1", port=int(url.rsplit(":", 1)[1]), rate=15.0)
        controller = DroidController(robot)
        try:
            yield rig, controller
        finally:
            controller.close()


@pytest.fixture
def panda_urdf(tmp_path):
    origins = [
        ("0 0 .333", "0 0 0"),
        ("0 0 0", "-1.5707963267948966 0 0"),
        ("0 -.316 0", "1.5707963267948966 0 0"),
        (".0825 0 0", "1.5707963267948966 0 0"),
        ("-.0825 .384 0", "-1.5707963267948966 0 0"),
        ("0 0 0", "1.5707963267948966 0 0"),
        (".088 0 0", "1.5707963267948966 0 0"),
        ("0 0 .107", "0 0 0"),
    ]
    limits = [
        (-2.8973, 2.8973),
        (-1.7628, 1.7628),
        (-2.8973, 2.8973),
        (-3.0718, -0.0698),
        (-2.8973, 2.8973),
        (-0.0175, 3.7525),
        (-2.8973, 2.8973),
    ]
    joints = []
    for i, (xyz, rpy) in enumerate(origins, 1):
        limit = (
            f'<axis xyz="0 0 1"/><limit lower="{limits[i - 1][0]}" upper="{limits[i - 1][1]}"/>'
            if i < 8
            else ""
        )
        joints.append(
            f'<joint name="panda_joint{i}" type="{"revolute" if i < 8 else "fixed"}"><parent link="panda_link{i - 1}"/><child link="panda_link{i}"/><origin xyz="{xyz}" rpy="{rpy}"/>{limit}</joint>'
        )
    path = tmp_path / "panda.urdf"
    path.write_text('<robot name="panda">' + "".join(joints) + "</robot>")
    return path

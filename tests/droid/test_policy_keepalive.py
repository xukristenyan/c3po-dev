"""Real loopback WebSockets exercise idle liveness and terminal failures."""

import threading
import time

import numpy as np
import pytest
import websocket
from websockets.exceptions import ConnectionClosed

from c3po.droid.policy import OpenPIDroidPolicy, pack, unpack

from .conftest import websocket_server


def test_heartbeats_work_before_and_between_predictions():
    idle = [threading.Event(), threading.Event()]
    requests = []
    actions = np.ones((15, 8), np.float32)

    def handler(ws):
        ws.send(pack({"policy_config": "pi05_droid"}))
        for index in range(2):
            # Idle longer than the inference timeout must not expire the connection.
            time.sleep(0.25)
            if not ws.ping().wait(1):
                ws.close(1011, "keepalive ping timeout")
                return
            idle[index].set()
            requests.append(unpack(ws.recv()))
            ws.send(pack({"actions": actions * (index + 1)}))

    with websocket_server(handler) as endpoint:
        policy = OpenPIDroidPolicy(endpoint, timeout=0.1)
        try:
            for index in range(2):
                assert idle[index].wait(2), "Idle client did not acknowledge a ping"
                np.testing.assert_array_equal(
                    policy.infer({"request": index}), actions * (index + 1)
                )
        finally:
            policy.close()
    assert requests == [{"request": 0}, {"request": 1}]


@pytest.mark.parametrize(
    "code,reason", [(1001, "server shutting down"), (1011, "keepalive ping timeout")]
)
def test_close_frame_reports_code_and_reason_without_replay(code, reason):
    requests = []

    def handler(ws):
        ws.send(pack({}))
        requests.append(ws.recv())
        ws.close(code, reason)

    with websocket_server(handler) as endpoint:
        policy = OpenPIDroidPolicy(endpoint, timeout=1)
        try:
            with pytest.raises(websocket.WebSocketConnectionClosedException) as caught:
                policy.infer({})
            assert str(code) in str(caught.value)
            assert reason in str(caught.value)
            with pytest.raises(websocket.WebSocketConnectionClosedException):
                policy.infer({})
        finally:
            policy.close()
    assert len(requests) == 1


def test_close_interrupts_a_pending_prediction():
    received = threading.Event()
    errors = []

    def handler(ws):
        ws.send(pack({}))
        ws.recv()
        received.set()
        try:
            ws.recv()
        except ConnectionClosed:
            pass

    with websocket_server(handler) as endpoint:
        policy = OpenPIDroidPolicy(endpoint, timeout=10)

        def infer():
            try:
                policy.infer({})
            except Exception as error:
                errors.append(error)

        worker = threading.Thread(target=infer, daemon=True)
        worker.start()
        try:
            assert received.wait(2)
            policy.close()
            worker.join(1)
            assert not worker.is_alive()
            assert len(errors) == 1
            assert isinstance(errors[0], websocket.WebSocketConnectionClosedException)
        finally:
            policy.close()
            worker.join(2)

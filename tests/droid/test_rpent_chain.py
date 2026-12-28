"""Optional cross-repository acceptance: real transports, software station/model."""

import concurrent.futures
import threading
import time
from contextlib import contextmanager
from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("rpent")
from robots.franka.c3po_server import C3poBackend, C3poEnvFacade, OpenPIDroidFacade
from robots.franka.env_client import FrankaEnvClient
from robots.franka.tools import FrankaPrimitives, dump_state
from components.models.openpi.client import Pi05VLAClient
from rpent.session import EnvState
from rpent.utils.rpc.http_rpc import HttpRpcClient, HttpRpcServer

from c3po.droid.controller import DQ, GRIPPER
from c3po.droid.geometry import PandaKinematics
from c3po.droid.policy import OpenPIDroidPolicy, pack, unpack
from c3po.droid.workstation import DroidWorkstation

from .conftest import websocket_server


@contextmanager
def rpc_server(facade):
    server = HttpRpcServer(("127.0.0.1", 0), facade._dispatch)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    client = HttpRpcClient(f"http://127.0.0.1:{server.server_address[1]}")
    try:
        yield client
    finally:
        client.close()
        server.shutdown()
        server.server_close()
        facade.close()
        thread.join(2.0)


def station_adapter(controller, panda_urdf):
    offset = np.eye(4)
    offset[2, 3] = 0.174
    kin = PandaKinematics(panda_urdf, offset)

    def capture(*, include_depth=True):
        station.observation_depths.append(include_depth)
        return {
            role: {
                "rgb": np.full((16, 24, 3), color, np.uint8),
                **({"depth_m": np.ones((16, 24), np.float32)} if include_depth else {}),
                "K": np.eye(3),
                "capture": {"fake": True},
                "calibration": {"fake": True},
            }
            for role, color in [("wrist", [255, 0, 0]), ("exterior", [0, 255, 0])]
        }

    # Supply the real workstation's owned state around the loopback controller.
    # Bypass only construction of external robot/camera connections.
    station = DroidWorkstation.__new__(DroidWorkstation)
    station.controller = controller
    station.kinematics = kin
    station.observer = SimpleNamespace(capture=capture)
    station.observation_depths = []
    station.config = {
        "tcp_source": "test fixture",
        "execute_horizon": 3,
        "workspace": dict(x_min=-2, x_max=2, y_min=-2, y_max=2, z_min=-2, z_max=2),
    }
    station._motion_lock = threading.Lock()
    station._planner = None
    return station


def test_vla_grasp_full_loopback_chain(rig, panda_urdf, tmp_path, monkeypatch):
    robot, controller = rig

    def forbidden(*args, **kwargs):
        raise AssertionError("VLA must not use position conversion, IK or native slew")

    monkeypatch.setattr("c3po.droid.controller.joint_target_action", forbidden)
    monkeypatch.setattr(controller, "execute_path", forbidden)
    monkeypatch.setattr(controller.robot, "slew_to", forbidden)
    model_inputs = []
    # Distinct joints/timesteps expose accidental position conversion, scaling,
    # reordering, or replay of the wrong horizon across the real RPC chain.
    model_actions = np.array(
        [
            [0.01 * (i + 1) * (-1) ** j * (j + 1) / 7 for j in range(7)] + [1.0]
            for i in range(5)
        ],
        dtype=np.float32,
    )
    model_actions[:, 7] = [0.25, 0.5, 0.75, 0.1, 0.9]

    def model_handler(ws):
        ws.send(pack({"fake": True}))
        for raw in ws:
            obs = unpack(raw)
            model_inputs.append(obs)
            time.sleep(0.12)  # A real inference gap while the controller holds.
            ws.send(pack({"actions": model_actions}))

    with websocket_server(model_handler) as endpoint:
        policy = OpenPIDroidPolicy(endpoint)
        try:
            station = station_adapter(controller, panda_urdf)
            with (
                rpc_server(C3poEnvFacade(C3poBackend(station, "task"))) as env_rpc,
                rpc_server(OpenPIDroidFacade(policy)) as model_rpc,
            ):
                env = FrankaEnvClient(env_rpc, reset_on_connect=False)
                model = Pi05VLAClient(model_rpc, embodiment="franka")
                predict = model.predict
                returned_chunks = []

                def checked_predict(*args, **kwargs):
                    assert "main_depths" not in args[0]
                    assert "extra_view_depths" not in args[0]
                    actions = predict(*args, **kwargs)
                    np.testing.assert_array_equal(actions, model_actions)
                    returned_chunks.append(actions.copy())
                    return actions

                monkeypatch.setattr(model, "predict", checked_predict)
                primitives = FrankaPrimitives(
                    env=env,
                    model=model,
                    task_description="task",
                    check_cancelled=lambda: None,
                )
                result = primitives.vla_grasp("pick the mug", max_chunks=2)
                assert result.data["ok"] and result.data["chunks_executed"] == 2
                assert result.data["last_chunk"]["steps"] == 3
                assert result.data["last_chunk"]["terminated"] is False
                assert result.data["last_chunk"]["info"]["task_success"] is None
                assert "main_depths" not in result.data["last_chunk"]["observation"]
                assert station.observation_depths == [False, False, False]
                assert "depth_unit" not in env.get_camera_meta()
                assert len(model_inputs) == 2
                assert len(returned_chunks) == 2
                assert model_inputs[0]["prompt"] == "pick the mug"
                np.testing.assert_array_equal(
                    model_inputs[0]["observation/wrist_image_left"][112, 112],
                    [255, 0, 0],
                )
                np.testing.assert_array_equal(
                    model_inputs[0]["observation/exterior_image_1_left"][112, 112],
                    [0, 255, 0],
                )
                moving = [data for _, data in robot.actions if np.any(data[DQ])]
                assert len(moving) == 6
                np.testing.assert_allclose(
                    np.asarray([data[DQ] for data in moving]),
                    np.vstack([model_actions[:3, :7], model_actions[:3, :7]]),
                    rtol=0,
                    atol=1e-8,
                )
                assert [data[GRIPPER][0] for data in moving] == [0, 0, 1, 0, 0, 1]
                state = EnvState(tmp_path / "artifacts")
                state.reset()
                record = dump_state(
                    primitives, state, command=None, result=None, elapsed_s=None
                )
                assert state.exists("wrist.png", step=record.step_idx)
                assert state.exists("camera_depth.npy", step=record.step_idx)
                assert station.observation_depths == [False, False, False, True]
                assert env.get_camera_meta()["depth_unit"] == "metres"
                rgb = env.get_observation(include_depth=False)
                assert "main_depths" not in rgb
                assert "extra_view_depths" not in rgb
                assert "depth_unit" not in env.get_camera_meta()
                assert len(record.state["raw_base_state"]["tcp_pose"]) == 7
        finally:
            policy.close()


def test_cancel_rpc_bypasses_inflight_motion_lock(rig, panda_urdf):
    _, controller = rig
    facade = C3poEnvFacade(C3poBackend(station_adapter(controller, panda_urdf), "task"))
    facade._backend.station.config["execute_horizon"] = 50
    with rpc_server(facade) as rpc, concurrent.futures.ThreadPoolExecutor(1) as pool:
        env = FrankaEnvClient(rpc, reset_on_connect=False)
        pending = pool.submit(env.chunk_step, np.tile([0.01] * 7 + [1.0], (50, 1)))
        time.sleep(0.15)
        start = time.monotonic()
        assert (
            len(rpc.call("env.get_robot_state", timeout_s=1)["raw_base_state"]["q"])
            == 7
        )
        assert rpc.call("env.cancel", timeout_s=1)["ok"]
        with pytest.raises(Exception, match="cancel"):
            pending.result(timeout=1)
        assert time.monotonic() - start < 0.5

        with pytest.raises(Exception, match="paused"):
            env.chunk_step(np.zeros((1, 8)))
        assert rpc.call("env.resume", timeout_s=1)["ok"]
        facade._backend.station.config["execute_horizon"] = 1
        assert env.chunk_step(np.zeros((1, 8)))["steps"] == 1

# RPent on the DROID workstation

The optional `c3po.droid` package runs official OpenPI `pi05_droid` actions on
the existing Panda/Robotiq r2d2 station. RPent selects it with
`--robot franka --env-backend c3po`. Normal c3po `Robot.step()` remains supported.

## Scope of the adapter

The VLA compatibility path needs observation/key/image formatting, the OpenPI
transport, RPent RPC bindings, and paced DROID action dispatch. Model action
values pass through RPent without position/velocity conversion; deployment
clipping and gripper binarization happen once at dispatch. r2d2's existing
control implementation and gains are not changed by this adapter.

The home script is an optional operator tool. cuRobo is connected for Cartesian
primitives and workstation home requests. VLA execution uses model controls
directly. FK/workspace checks validate actions without rewriting model controls.

Workspace, freshness, timeout and cancellation checks govern execution.
Cartesian primitives use IK/path execution to turn TCP requests into joint paths.

## Install and configure

Use Python 3.10–3.12. From an activated environment in `~/projects/RPent`:

```bash
uv pip install -e . -e '../c3po[droid]' -e ~/tools/robot-tools
python -m c3po.droid.configure \
  --beyond-pick-root ~/projects/beyond-pick-real \
  --output-directory ~/projects/c3po/config/droid/local
```

The generator only reads existing files and writes a new profile. It refuses to
overwrite files. `robot.yaml` contains workstation, camera and service addresses,
home joints, workspace bounds, nominal TCP offset, execution horizon and calibration
paths. It uses the current `scene-camera.json` and `wrist-camera.json`, preserving
their camera-to-parent direction. The wrist export is
`T_tcp_camera = inverse(T_flange_tcp) @ T_flange_camera`.

The default TCP is +0.174 m along flange z for the nominal Robotiq setup.
The profile sets a 0.8 m upper TCP height bound and models the table over
the configured XY workspace, with its measured upper surface from
`real-constructor.json`. Review these explicit geometry assumptions for hardware
acceptance. This is configuration conversion, not a new physical calibration.

## Control contracts

| Boundary | Format |
|---|---|
| Official model input | RGB `uint8`, padded to 224×224; exterior left + wrist left; 7 joints in radians; gripper 0 open / 1 closed; prompt |
| Official model output | `[T,8]`: 7 normalized DROID joint-velocity controls and absolute gripper position |
| r2d2 action | `follower/joint_velocity[7]`, `follower/gripper_position[1]`, one action per 1/15 s |
| Measured state | Joint position radians, joint velocity rad/s, normalized gripper position |
| RPent primitives | Base-frame TCP translation in metres; extrinsic xyz Euler rotation in radians |

Model actions are clipped to [-1,1] once at the execution boundary; the gripper is binarized at >0.5, matching
the official DROID example. No extra normalization, IK or gain conversion is
applied to model output. The default execution horizon is 10 actions, configured
independently of returned T. Shapes, finite values, joint order and station rate
are checked before execution.

The OpenPI client only checks the finite numeric `[T,8]` contract and preserves
model values, including the continuous gripper prediction. RPent's VLA RPC
adds/removes the batch dimension without changing those values. Only
`DroidController.execute_chunk` applies the deployment clipping/gripper rule.
The VLA path never calls `joint_target_action`, `execute_path`, IK, or native
slew. The cross-repository loopback test asserts raw RPC values,
emitted joint values/order and gripper processing, and fails if VLA calls the
position conversion, joint-path executor or native slew.

Ordinary primitives use the configured robot-tools cuRobo service with the
Panda/2F85 model, flange `panda_link8` and base `panda_link0`. Cartesian paths use
service IK/planning, then the exact retimed joint path is collision-checked.
Joint targets become `clip((q_ref-q_measured)/(0.2*[1,1,.7,1,1,1,.6]), -1,1)`.
Network delay means r2d2 reanchors at a slightly different measured q. The
executor rejects >0.4 rad tracking errors while sending each reference once.
It does not add a settlement phase or reject the final measured joint/TCP error.
Returned errors describe the measured result; `ok` with `completion="reference_dispatched"`
means reference dispatch ended, not that the physical target was reached.
Workstation home is an explicit, cancellable joint trajectory that preserves
the gripper; connecting never homes or opens it.

The receiver runs independently of inference and execution. State receipt must
be fresh within 0.35 s. After first execution the sender maintains zero-arm
commands during inference gaps, completion, and cancellation, retaining the last
gripper target. Cancellation latches until explicit resume. Deadline misses abort
instead of bursting queued actions. Command failures remain separate from state
reads; a failed motion does not by itself hide measured state. Disconnection can prevent any stop command
from arriving; use the physical stop for hardware incidents.

Geometric collision checks cover the configured table and robot model for
ordinary primitives. VLA uses joint/workspace bounds but has no scene collision
planner. Scene objects and carried objects are not added to this profile's world.

## Model server and RPent

In a separate official OpenPI checkout/environment on the inference computer:

```bash
uv run scripts/serve_policy.py --port 8000 policy:checkpoint \
  --policy.config=pi05_droid \
  --policy.dir=gs://openpi-assets/checkpoints/pi05_droid
```

Forward that port to workstation `localhost:8000`, or supply its reachable
WebSocket address. The server owns checkpoint loading and normalization. Generic
OpenPI metadata cannot prove checkpoint identity: retain the server launch config.
The RPent RoboLab joint-position checkpoint is a different control contract.

After hardware acceptance, this command permits planner-triggered robot motion:

```bash
rpent --robot franka --env-backend c3po --task-id 1 \
  --robot-config ~/projects/c3po/config/droid/local/robot.yaml \
  --am-endpoint ws://localhost:8000 \
  --planner codex --model gpt-6.2-astra
```

The bridge starts local Env/VLA RPC services and attaches to externally managed
r2d2, OpenPI, FastFS and cuRobo services. It closes only its own connections and
resources. FastFS uses atomic rectified stereo pairs and returns depth in metres,
with the existing wrist gripper mask. Camera and robot state are asynchronous;
metadata does not claim exposure synchronization. RPent saves full-resolution
RGB-D, intrinsics and TCP poses; only model images are resized.

## Tests

From c3po, run `pytest tests/droid -q`. The cross-repository tests also require
RPent installed. They use real WebSocket/HTTP transports with fake r2d2 and
OpenPI endpoints on loopback, including `vla_grasp`, pacing, cancellation, delayed
inference, malformed actions, stale feedback, geometry and saved artifacts.
Fake inference verifies integration, not model quality or successful grasping.

Official contracts: [DROID deployment](https://github.com/Physical-Intelligence/openpi/tree/main/examples/droid),
[DROID policy inputs](https://github.com/Physical-Intelligence/openpi/blob/main/src/openpi/policies/droid_policy.py).

## Operator home command

From the c3po repository, `python scripts/go_home.py` sends one native slew to
`config/droid-reset-pose.json` at 50% speed, preserving the gripper opening.
It waits for the matching server result and checks the final joint error.
This standalone command requires a stationary DROID arm and exclusive control
of the station. Native slew does not plan around obstacles and cannot be
software-cancelled; Ctrl+C or disconnect does not stop the arm.

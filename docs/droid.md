# Run RPent on the DROID workstation

Use the existing Panda/Robotiq station with the `c3po` backend and OpenPI
`pi05_droid` model.

## Install

Use Python 3.10–3.12. From an activated environment in `~/projects/RPent`:

```bash
uv pip install -e . -e '../c3po[droid]' -e ~/tools/robot-tools
```

## Calibration and configuration

Use the existing profile in `config/droid/local/`:

- `robot.yaml`: station/service addresses, robot settings, and calibration paths.
- `external.yaml`: external camera pose relative to the robot base.
- `wrist.yaml`: wrist camera pose relative to the TCP.

`robot.yaml` selects the two calibration files under `perception.calibration`.
When moving or sharing the profile, update its file paths to match the receiving
machine, including the URDF and wrist mask paths.

Reuse the profile while the setup is unchanged; configuration generation is not
part of normal startup. If camera mounting or the TCP changes, update the affected
calibration and robot settings together. Keep the coordinate-frame fields in the
camera YAMLs alongside their translation and quaternion values.

## Start services and run

Start r2d2 on the robot station, FastFS for stereo depth, and cuRobo for Cartesian
moves and home requests. Their addresses must match `robot.yaml`; RPent connects
to these services but does not start them.

`move_delta` and `rotate_delta` repeatedly read measured joints and correct the
remaining TCP error with cuRobo's `ik_only` mode. Each correction targets at most
2 cm per base-frame axis and 0.1 rad of rotation. Each segment uses joint
interpolation retimed at 15 Hz, with joint-limit, table, and self-collision checks.
Intermediate TCP motion is not constrained to an exact Cartesian line.

These primitives return `ok: true` only when measured position error is at most
5 mm and orientation error is at most 0.04 rad. They stop corrections after a
15 s command budget or a bounded iteration count and return `ok: false` if the
target is not reached. A pending cuRobo request retains its service timeout;
no further motion starts after the budget expires. Cancellation, stale state,
and rejected paths abort the call. Additional IK requests and segment execution
add latency; this is not the RLinf Cartesian impedance controller.

VLA action chunks bypass this planner. With the standard 15-step `pi05_droid`
output and `execute_horizon: 15`, `max_chunks=5` executes at most 75 action steps,
with a fresh observation and inference between chunks. At 15 Hz, that is about
5 seconds of action commands plus observation, transport, and inference time.

During `vla_grasp`, the first observation and each chunk's final observation
contain fresh RGB images and measured robot state without FastFS depth
reconstruction. RPent's state capture still requests aligned RGB-D for saved
artifacts and pixel back-projection. Keep FastFS running for those captures.

In the OpenPI checkout and its own environment on the inference computer:

```bash
uv run scripts/serve_policy.py --port 8000 policy:checkpoint \
  --policy.config=pi05_droid \
  --policy.dir=gs://openpi-assets/checkpoints/pi05_droid
```

Forward port 8000 to workstation `localhost:8000`, or replace `--am-endpoint`
below with the model server's reachable WebSocket address.

Back in the RPent environment, run the task. This command enables robot motion:

```bash
rpent --robot franka --env-backend c3po --task-id 1 \
  --robot-config ~/projects/c3po/config/droid/local/robot.yaml \
  --am-endpoint ws://localhost:8000 \
  --planner codex --model gpt-6.2-astra
```

Choose `--task-id` for the task you intend to run. Connecting does not home the
arm or open the gripper.

## Optional: return home

With the arm stationary and no other controller running, from the c3po directory:

```bash
python scripts/go_home.py
```

This moves to `config/droid-reset-pose.json` at 50% native speed and preserves
the gripper opening. It does not avoid obstacles; Ctrl+C or disconnect does not
stop this native motion.

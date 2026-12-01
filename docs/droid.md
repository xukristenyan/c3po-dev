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

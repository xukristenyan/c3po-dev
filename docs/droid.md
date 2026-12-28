# DROID motion for beyond-pick-real

The workstation uses the Panda and Robotiq calibration in `config/droid/local`.
Check the URDF and wrist mask paths in `robot.yaml` when moving the checkout.
The camera files describe the exterior camera relative to the base and the wrist
camera relative to the TCP.

Install the `droid` extra and the local robot-tools package in the same Python
environment. The workstation connects to r2d2, FastFS for stereo depth, and
cuRobo for motion planning and trajectory checks. It leaves service startup
to the operator.

## How motion completes

`move_delta` and `rotate_delta` read measured joints before each correction and
request endpoint IK from cuRobo. A correction targets at most 2 cm per base
axis and 0.1 rad of rotation. The controller follows joint interpolation
retimed at 15 Hz. Joint limits, table collisions, and self-collisions are
checked on the retimed path. The TCP can deviate from a straight line.

The final measured position and orientation must be within 5 mm and 0.04 rad
of the target for `ok` to be true. Corrections end after 15 seconds or a bounded
number of iterations. A pending planning request keeps its own timeout.
Cancellation, stale state and rejected trajectories abort the call.

## Offline tests

The DROID tests use simulated devices and local loopback connections.

```bash
python -m pytest tests/droid tests/test_go_home.py
```

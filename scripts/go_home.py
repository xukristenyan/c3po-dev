#!/usr/bin/env python3
"""Copied from beyond-pick-real/scripts/go_home.py.

Return the real DROID arm to config/droid-reset-pose.json.

Usage (from c3po): python scripts/go_home.py

Running this script sends one native slew at 50% speed and keeps the current
gripper opening. It waits for the server's completion result. Native slew does
not plan around obstacles; Ctrl+C or disconnect does not stop the arm.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import secrets
import time

import numpy as np

# Preserve the source script's measured-error threshold without a beyond_pick dependency.
EXECUTION_JOINT_ERROR_RAD = 0.4


HOME_POSE = Path(__file__).resolve().parents[1] / "config/droid-reset-pose.json"
JOINT_ORDER = [f"panda_joint{i}" for i in range(1, 8)]


def joint_vector(value, name):
    joints = np.asarray(value, dtype=float)
    if joints.shape != (7,) or not np.isfinite(joints).all():
        raise ValueError(f"{name} must contain seven finite joint values")
    return joints


def load_home():
    pose = json.loads(HOME_POSE.read_text())
    if pose["joint_order"] != JOINT_ORDER:
        raise ValueError(f"Unexpected joint order in {HOME_POSE}")
    return joint_vector(pose["joints"], "Home pose")


def go_home(robot, target, *, speed_scale=0.5, timeout=150.0):
    """Send one home command and return its measured maximum joint error."""
    target = joint_vector(target, "Home pose")
    if not np.isfinite(speed_scale) or not 0.1 <= speed_scale <= 1.0:
        raise ValueError("speed-scale must be within [0.1, 1.0]")
    if not np.isfinite(timeout) or timeout <= 0:
        raise ValueError("timeout must be positive and finite")
    if (
        robot.station_model != "droid"
        or robot.joint_names.get("follower") != JOINT_ORDER
    ):
        raise ValueError(
            "Expected a DROID station with panda_joint1 through panda_joint7"
        )
    policy = robot.native_slew_policy
    observation = robot.step(None)
    start = joint_vector(observation["follower/joint_position"], "Measured joints")
    velocity = joint_vector(
        observation["follower/joint_velocity"], "Measured velocities"
    )
    if np.max(np.abs(velocity)) > 0.01:
        raise ValueError(
            "Arm is moving; wait until it is stationary before returning home"
        )
    gripper = np.asarray(observation["follower/gripper_position"], dtype=float)
    if (
        gripper.shape != (1,)
        or not np.isfinite(gripper).all()
        or not 0 <= gripper[0] <= 1
    ):
        raise ValueError("Expected one finite gripper position within [0, 1]")
    grip = float(gripper[0])
    request_id = secrets.token_hex(12)
    result = None

    def on_status(event, message, data):
        nonlocal result
        if (
            event in {"native_slew_complete", "native_slew_failed"}
            and data
            and data.get("request_id") == request_id
        ):
            result = event, message, data

    previous_callback = robot.on_status
    robot.on_status = on_status
    try:
        robot.slew_to(
            target,
            start=start,
            gripper=grip,
            start_gripper=grip,
            request_id=request_id,
            policy=policy,
            speed_scale=speed_scale,
        )
        deadline = time.monotonic() + timeout
        while result is None:
            if time.monotonic() >= deadline:
                raise TimeoutError(
                    "Home result missing; arm state unknown. Use the physical emergency stop."
                )
            robot.step(None)
        event, message, data = result
        if event == "native_slew_failed":
            raise RuntimeError(f"Home motion failed: {message}")
        final = joint_vector(data["joints"], "Final measured joints")
        error = float(np.max(np.abs(final - target)))
        if error > EXECUTION_JOINT_ERROR_RAD:
            raise RuntimeError(f"Home not reached: maximum joint error {error:.6f} rad")
        return error
    finally:
        robot.on_status = previous_callback


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--host", default="10.42.0.1")
    parser.add_argument("--port", type=int, default=9090)
    parser.add_argument(
        "--speed-scale",
        type=float,
        default=0.5,
        help="Native slew speed scale, 0.1 to 1.0 (default: 0.5)",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=150.0,
        help="Seconds to wait for the home result (default: 150)",
    )
    args = parser.parse_args(argv)
    if not np.isfinite(args.speed_scale) or not 0.1 <= args.speed_scale <= 1.0:
        parser.error("speed-scale must be within [0.1, 1.0]")
    if not np.isfinite(args.timeout) or args.timeout <= 0:
        parser.error("timeout must be positive and finite")
    target = load_home()
    for key in ("NO_PROXY", "no_proxy"):
        os.environ[key] = ",".join(filter(None, [os.environ.get(key), args.host]))

    from c3po import Robot

    print(
        f"Returning to home at {args.speed_scale:.0%} native speed; keeping gripper opening.",
        flush=True,
    )
    with Robot(host=args.host, port=args.port, rate=15) as robot:
        error = go_home(
            robot, target, speed_scale=args.speed_scale, timeout=args.timeout
        )
    print(f"Home reached. Maximum joint error: {error:.6f} rad.")


if __name__ == "__main__":
    main()

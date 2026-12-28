"""Single-reader, single-writer DROID execution with measured-state feedback."""

from __future__ import annotations

import logging
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np

from c3po import Robot

LOG = logging.getLogger(__name__)
JOINT_NAMES = [f"panda_joint{i}" for i in range(1, 8)]
Q = "follower/joint_position"
DQ = "follower/joint_velocity"
GRIPPER = "follower/gripper_position"
TARGET_GAIN = 0.2 * np.array([1.0, 1.0, 0.7, 1.0, 1.0, 1.0, 0.6])
RATE = 15.0


def finite_array(value, shape: tuple[int, ...], name: str) -> np.ndarray:
    """Require a finite numeric array with an exact shape."""
    raw = np.asarray(value)
    if raw.dtype.kind not in "iuf":
        raise ValueError(f"{name} must contain numeric values")
    array = raw.astype(float)
    if array.shape != shape or not np.isfinite(array).all():
        raise ValueError(f"{name} must be finite with shape {shape}; got {array.shape}")
    return array


def check_chunk(actions, *, max_steps: int = 256) -> np.ndarray:
    """Check the DROID [T,8] contract without altering model action values."""
    raw = np.asarray(actions)
    if raw.dtype.kind not in "iuf":
        raise ValueError("DROID actions must contain numeric values")
    if (
        raw.ndim != 2
        or raw.shape[1] != 8
        or not 1 <= len(raw) <= max_steps
        or not np.isfinite(raw).all()
    ):
        raise ValueError(
            f"Expected finite [1..{max_steps},8] DROID actions; got {raw.shape}"
        )
    return raw.copy()


def validate_chunk(actions, *, max_steps: int = 256) -> np.ndarray:
    """Apply DROID deployment postprocessing once, at the execution boundary.

    Clip controls and binarize the gripper, without position conversion, gain
    compensation, IK, or model normalization. Inference uses check_chunk only.
    """
    array = check_chunk(actions, max_steps=max_steps).astype(float)
    result = np.clip(array, -1.0, 1.0)
    result[:, 7] = array[:, 7] > 0.5
    return result


def joint_target_action(target, measured, *, max_error: float = 0.4) -> np.ndarray:
    """Convert radian references to r2d2 normalized target increments.

    r2d2 reanchors at its own current q; network delay prevents exact equality.
    """
    error = finite_array(target, (7,), "target") - finite_array(
        measured, (7,), "measured"
    )
    if np.max(np.abs(error)) > max_error:
        raise RuntimeError(f"Joint tracking error exceeds {max_error} rad")
    return np.clip(error / TARGET_GAIN, -1.0, 1.0)


@dataclass
class _Job:
    step: Callable[[dict, int], np.ndarray | None]
    done: threading.Event = field(default_factory=threading.Event)
    cancel: threading.Event = field(default_factory=threading.Event)
    error: BaseException | None = None
    count: int = 0


class DroidController:
    """Own Robot reads/writes; construction only reads, and never resets.

    After the first explicit execution, idle ticks send zero arm commands while
    retaining the last gripper target. Transport loss can prevent this hold;
    this controller is not a replacement for a hardware stop.
    """

    def __init__(
        self,
        robot: Robot,
        *,
        state_timeout: float = 0.35,
        check_action: Callable[[dict, np.ndarray], None] | None = None,
    ):
        if robot.joint_names.get("follower") != JOINT_NAMES:
            raise ValueError("DROID requires panda_joint1..7 in follower order")
        if set(robot.action_keys) != {DQ, GRIPPER} or robot.control_rate != RATE:
            raise ValueError("DROID requires joint_velocity/gripper_position at 15 Hz")
        if not np.isfinite(state_timeout) or state_timeout <= 1 / RATE:
            raise ValueError("state_timeout must exceed one 15 Hz period")
        self.robot = robot
        self.state_timeout = state_timeout
        self.check_action = check_action
        self._lock = threading.Condition(threading.RLock())
        self._execution = threading.Lock()
        self._stop = threading.Event()
        self._cancelled = threading.Event()
        self._snapshot: dict = {}
        self._times: dict = {}
        self._receive_error: BaseException | None = None
        self._send_error: BaseException | None = None
        self._job: _Job | None = None
        self._armed = False
        self._gripper: float | None = None
        self._threads = [
            threading.Thread(target=fn, daemon=True, name=name)
            for fn, name in [
                (self._receive, "droid-receive"),
                (self._send, "droid-execute"),
            ]
        ]
        for thread in self._threads:
            thread.start()
        try:
            self.snapshot(wait=5.0)
        except BaseException:
            self.close()
            raise

    def _receive(self):
        try:
            while not self._stop.is_set():
                obs = self.robot.receive_observation(timeout=1.0)
                times = self.robot.observation_timestamps
                finite_array(obs[Q], (7,), Q)
                finite_array(obs[DQ], (7,), DQ)
                grip = finite_array(obs[GRIPPER], (1,), GRIPPER)[0]
                if not 0 <= grip <= 1:
                    raise ValueError("Measured DROID gripper must be in [0,1]")
                with self._lock:
                    self._snapshot, self._times = obs, times
                    if not self._armed:
                        self._gripper = float(grip)
                    self._lock.notify_all()
        except BaseException as exc:
            if not self._stop.is_set():
                with self._lock:
                    self._receive_error = exc
                    self._lock.notify_all()
                LOG.exception("DROID observation stream failed")

    def snapshot(self, *, wait: float = 0.0, after: float | None = None) -> dict:
        """Return fresh measured state, optionally received after a monotonic time."""
        deadline = time.monotonic() + wait
        with self._lock:
            while True:
                if self._receive_error is not None:
                    raise RuntimeError(
                        f"DROID observation stream failed: {self._receive_error}"
                    ) from self._receive_error
                if self._stop.is_set():
                    raise RuntimeError("DROID controller is closed")
                now = time.monotonic()
                missing = [
                    k
                    for k in (Q, DQ, GRIPPER)
                    if k not in self._snapshot
                    or now - self._times.get(k, 0) > self.state_timeout
                    or (after is not None and self._times.get(k, 0) <= after)
                ]
                if not missing:
                    return {k: v.copy() for k, v in self._snapshot.items()}
                remaining = deadline - now
                if remaining <= 0:
                    raise TimeoutError(
                        f"Missing, stale, or not yet updated observations: {missing}"
                    )
                self._lock.wait(remaining)

    def _write(self, action):
        self.robot.send_action({DQ: action[:7], GRIPPER: action[7:8]})
        self._gripper = float(action[7])

    def _hold(self):
        if self._armed and self._gripper is not None:
            self._write(np.r_[np.zeros(7), self._gripper])

    def _finish(self, job, error=None):
        job.error = error
        with self._lock:
            self._job = None
        job.done.set()

    def _send(self):
        period = 1 / RATE
        deadline = time.monotonic() + period
        try:
            while not self._stop.wait(max(0.0, deadline - time.monotonic())):
                now = time.monotonic()
                with self._lock:
                    job = self._job
                try:
                    if job is not None:
                        if now - deadline > period:
                            raise TimeoutError(
                                "Missed DROID dispatch deadline; refusing catch-up burst"
                            )
                        if job.cancel.is_set() or self._cancelled.is_set():
                            raise InterruptedError("DROID execution cancelled")
                        observation = self.snapshot()
                        action = job.step(observation, job.count)
                        if action is None:
                            self._hold()
                            self._finish(job)
                        else:
                            if self.check_action is not None:
                                self.check_action(observation, action)
                            self._write(action)
                            job.count += 1
                    elif self._armed:
                        self._hold()
                except BaseException as exc:
                    try:
                        self._hold()
                    except Exception:
                        LOG.exception("DROID hold could not reach the station")
                    if job is not None:
                        self._finish(job, exc)
                    if not isinstance(exc, InterruptedError):
                        LOG.exception("DROID command failed")
                    if job is None:
                        with self._lock:
                            self._send_error = exc
                        break
                # No catch-up packets after scheduler delays.
                deadline = max(deadline + period, now + period)
        finally:
            try:
                self._hold()
            except Exception:
                LOG.exception("Final DROID hold could not reach the station")
            with self._lock:
                if self._job is not None:
                    self._finish(self._job, RuntimeError("DROID controller stopped"))

    def _run(self, step, *, timeout: float) -> int:
        if not self._execution.acquire(blocking=False):
            raise RuntimeError("Another DROID motion is active")
        try:
            self.snapshot()
            self.check_cancelled()
            job = _Job(step)
            with self._lock:
                if self._send_error is not None:
                    raise RuntimeError(
                        f"DROID command stream failed: {self._send_error}"
                    ) from self._send_error
                self._armed = True
                self._job = job
            if not job.done.wait(timeout):
                job.cancel.set()
                job.done.wait(2 / RATE)
                raise TimeoutError("DROID execution timeout")
            if job.error is not None:
                raise job.error
            return job.count
        finally:
            self._execution.release()

    def execute_chunk(self, actions, *, horizon: int | None = None) -> int:
        """Send model DROID controls at 15 Hz; never convert them to a joint path."""
        chunk = validate_chunk(actions)
        if horizon is not None:
            if (
                isinstance(horizon, bool)
                or not isinstance(horizon, int)
                or horizon <= 0
            ):
                raise ValueError("horizon must be a positive integer")
            chunk = chunk[:horizon]
        return self._run(
            lambda obs, i: chunk[i] if i < len(chunk) else None,
            timeout=(len(chunk) + 3) / RATE + 2,
        )

    def execute_path(self, positions, *, deadline: float | None = None) -> int:
        """Send references until complete or the monotonic deadline; preserve grip."""
        path = np.asarray(positions, float)
        if (
            path.ndim != 2
            or path.shape[1] != 7
            or not 1 <= len(path) <= 20000
            or not np.isfinite(path).all()
        ):
            raise ValueError("positions must be finite [1..20000,7]")
        if deadline is not None and not np.isfinite(deadline):
            raise ValueError("deadline must be a finite monotonic time")
        grip = self._gripper
        if grip is None or not np.isfinite(grip) or not 0 <= grip <= 1:
            raise ValueError("gripper must be in [0,1]")

        def step(obs, i):
            if i >= len(path) or (
                deadline is not None and time.monotonic() >= deadline
            ):
                return None
            return np.r_[joint_target_action(path[i], obs[Q]), grip]

        timeout = (len(path) + 3) / RATE + 2
        if deadline is not None:
            timeout = min(timeout, max(0.0, deadline - time.monotonic()) + 3 / RATE + 2)
        return self._run(
            step,
            timeout=timeout,
        )

    def set_gripper(self, *, open: bool, seconds: float = 1.0) -> int:
        """Hold the arm and command absolute gripper position for a bounded time."""
        if not np.isfinite(seconds) or not 0 < seconds <= 5:
            raise ValueError("gripper duration must be within (0,5] seconds")
        return self.execute_chunk(
            np.tile(
                np.r_[np.zeros(7), 0.0 if open else 1.0],
                (int(np.ceil(seconds * RATE)), 1),
            )
        )

    def cancel(self) -> None:
        """Cancel the current execution at the next 15 Hz tick."""
        self._cancelled.set()
        with self._lock:
            if self._job is not None:
                self._job.cancel.set()

    def check_cancelled(self) -> None:
        """Reject further motion or planning until cancellation is resumed."""
        if self._cancelled.is_set():
            raise InterruptedError(
                "DROID execution is paused; explicitly resume before motion"
            )

    def resume(self) -> None:
        """Allow new execution after cancelled operations have drained."""
        with self._lock:
            if self._job is not None:
                raise RuntimeError("Cannot resume while a DROID job is active")
            self._cancelled.clear()

    def close(self) -> None:
        """Request a final hold, then close the owned Robot connection."""
        if self._stop.is_set():
            return
        self.cancel()
        self._stop.set()
        self._threads[1].join(timeout=2.0)
        self.robot.close()
        self._threads[0].join(timeout=2.0)

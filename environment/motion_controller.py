"""Non-blocking Ruckig motion primitives for the powder-weighing spoon.

This module does not create a SimulationApp and does not advance physics.
The environment calls ``update`` exactly once per physics step and applies
the returned pose through its existing kinematic rigid-body view.
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass
from enum import Enum

import numpy as np
from ruckig import InputParameter, OutputParameter, Result, Ruckig


# Pose order: [x, y, z, roll, pitch, yaw]. Linear units are metres and
# rotational units are radians.
DEFAULT_MAX_VELOCITY = np.asarray(
    [3.0, 3.0, 3.0, 2.5, 2.5, 2.5],
    dtype=np.float64,
)
DEFAULT_MAX_ACCELERATION = np.asarray(
    [9.0, 9.0, 9.0, 17.0, 17.0, 17.0],
    dtype=np.float64,
)
DEFAULT_MAX_JERK = np.asarray(
    [4500.0, 4500.0, 4500.0, 8500.0, 8500.0, 8500.0],
    dtype=np.float64,
)


class MotionKind(str, Enum):
    """Supported high-level spoon motion primitives."""

    SHAKE = "shake"
    INCLINE = "incline"
    ROLL = "roll"
    SETTLE = "settle"


@dataclass(frozen=True)
class MotionCommand:
    """One high-level motion request.

    ``amplitude`` is a displacement in metres for ``shake``. For ``incline``
    it is the absolute target pitch in degrees; for ``roll`` it is the
    relative oscillation angle in degrees. It is ignored for ``settle``.
    """

    kind: MotionKind
    amplitude: float = 0.0
    speed_factor: float = 0.05


def _pose_vector(pose, name: str) -> np.ndarray:
    value = np.asarray(pose, dtype=np.float64)
    if value.shape != (6,) or not np.all(np.isfinite(value)):
        raise ValueError(f"{name} must contain exactly 6 finite values")
    return value


def _positive_limit(values, name: str) -> np.ndarray:
    value = _pose_vector(values, name)
    if np.any(value <= 0.0):
        raise ValueError(f"{name} must contain only positive values")
    return value


def _nearest_equivalent_angles(
    target: np.ndarray,
    current: np.ndarray,
) -> np.ndarray:
    """Return the Euler representation nearest to the current angles."""
    return current + (target - current + math.pi) % (2.0 * math.pi) - math.pi


class RuckigMotionController:
    """Generate non-blocking jerk-limited poses for macro actions."""

    def __init__(
        self,
        initial_pose,
        control_dt: float,
        *,
        position_lower,
        position_upper,
        rotation_lower,
        rotation_upper,
        max_velocity=DEFAULT_MAX_VELOCITY,
        max_acceleration=DEFAULT_MAX_ACCELERATION,
        max_jerk=DEFAULT_MAX_JERK,
    ) -> None:
        control_dt = float(control_dt)
        if not math.isfinite(control_dt) or control_dt <= 0.0:
            raise ValueError("control_dt must be positive and finite")

        self._position_lower = _pose_vector(
            (*position_lower, *rotation_lower),
            "lower pose limits",
        )
        self._position_upper = _pose_vector(
            (*position_upper, *rotation_upper),
            "upper pose limits",
        )
        if np.any(self._position_lower >= self._position_upper):
            raise ValueError("every lower pose limit must be below its upper")

        self._base_max_velocity = _positive_limit(
            max_velocity,
            "max_velocity",
        )
        self._base_max_acceleration = _positive_limit(
            max_acceleration,
            "max_acceleration",
        )
        self._base_max_jerk = _positive_limit(max_jerk, "max_jerk")

        self._otg = Ruckig(6, control_dt)
        self._input = InputParameter(6)
        self._output = OutputParameter(6)
        self._targets: deque[np.ndarray] = deque()
        self._active = False
        self._command: MotionCommand | None = None
        self.reset(initial_pose)

    @property
    def active(self) -> bool:
        """Whether at least one Ruckig trajectory segment is still active."""
        return self._active

    @property
    def command(self) -> MotionCommand | None:
        """The currently executing high-level motion command."""
        return self._command

    @property
    def current_pose(self) -> np.ndarray:
        """Return the controller's current [xyz, rpy] pose."""
        return np.asarray(
            self._input.current_position,
            dtype=np.float64,
        ).copy()

    def reset(self, pose) -> None:
        """Synchronize Ruckig with an externally established spoon pose."""
        pose = _pose_vector(pose, "pose")
        self._output = OutputParameter(6)
        self._input.current_position = pose.tolist()
        self._input.current_velocity = [0.0] * 6
        self._input.current_acceleration = [0.0] * 6
        self._input.target_position = pose.tolist()
        self._input.target_velocity = [0.0] * 6
        self._input.target_acceleration = [0.0] * 6
        self._set_speed_factor(0.05)
        self._targets.clear()
        self._active = False
        self._command = None

    def start(self, command: MotionCommand) -> bool:
        """Start a primitive and return whether it has no moving segment."""
        if self._active:
            raise RuntimeError("a Ruckig motion is already active")
        if not isinstance(command.kind, MotionKind):
            command = MotionCommand(
                MotionKind(command.kind),
                command.amplitude,
                command.speed_factor,
            )
        if (
            not math.isfinite(command.amplitude)
            or not math.isfinite(command.speed_factor)
            or command.speed_factor <= 0.0
        ):
            raise ValueError(
                "amplitude must be finite and speed_factor must be positive"
            )

        self._set_speed_factor(command.speed_factor)
        self._command = command
        self._targets = deque(self._build_targets(command))
        if not self._targets:
            self._active = False
            return True

        self._start_next_target()
        self._active = True
        return False

    def update(self) -> tuple[np.ndarray, bool]:
        """Advance one Ruckig tick and return ``(pose, motion_finished)``."""
        if not self._active:
            return self.current_pose, True

        result = self._otg.update(self._input, self._output)
        if result not in (Result.Working, Result.Finished):
            raise RuntimeError(
                f"Ruckig trajectory generation failed: {result}"
            )

        pose = np.asarray(self._output.new_position, dtype=np.float64)
        self._output.pass_to_input(self._input)

        if result == Result.Finished:
            if self._targets:
                self._start_next_target()
                return pose, False
            self._active = False
            return pose, True
        return pose, False

    def _set_speed_factor(self, factor: float) -> None:
        self._input.max_velocity = (
            factor * self._base_max_velocity
        ).tolist()
        self._input.max_acceleration = (
            factor * self._base_max_acceleration
        ).tolist()
        self._input.max_jerk = (factor * self._base_max_jerk).tolist()

    def _build_targets(self, command: MotionCommand) -> list[np.ndarray]:
        base = self.current_pose
        amplitude = float(command.amplitude)

        if command.kind == MotionKind.SETTLE:
            targets = []
        elif command.kind == MotionKind.SHAKE and math.isclose(
            amplitude, 0.0, abs_tol=1.0e-12
        ):
            targets = []
        elif command.kind == MotionKind.SHAKE:
            outward = base.copy()
            outward[0] += amplitude
            targets = [outward, base]
        elif command.kind == MotionKind.INCLINE:
            inclined = base.copy()
            # Incline commands specify an absolute pitch. This keeps repeated
            # policy commands from accumulating angle across macro actions.
            inclined[4] = math.radians(amplitude)
            targets = [inclined]
        elif command.kind == MotionKind.ROLL and math.isclose(
            amplitude, 0.0, abs_tol=1.0e-12
        ):
            targets = []
        elif command.kind == MotionKind.ROLL:
            positive = base.copy()
            negative = base.copy()
            positive[3] += math.radians(amplitude)
            negative[3] -= math.radians(amplitude)
            targets = [positive, negative, base]
        else:
            raise ValueError(f"unsupported motion kind: {command.kind}")

        for target in targets:
            if np.any(target < self._position_lower) or np.any(
                target > self._position_upper
            ):
                raise ValueError(
                    f"{command.kind.value} target {target.tolist()} exceeds "
                    "the configured spoon pose limits"
                )
        return targets

    def _start_next_target(self) -> None:
        target = self._targets.popleft().copy()
        current_rpy = np.asarray(
            self._input.current_position[3:],
            dtype=np.float64,
        )
        target[3:] = _nearest_equivalent_angles(target[3:], current_rpy)
        self._input.target_position = target.tolist()
        self._input.target_velocity = [0.0] * 6
        self._input.target_acceleration = [0.0] * 6

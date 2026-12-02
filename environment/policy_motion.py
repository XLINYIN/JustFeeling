"""Per-spoon Ruckig targets sampled on the PhysX clock."""

from dataclasses import dataclass

import numpy as np


@dataclass
class PolicyMotion:
    poses: np.ndarray
    stages: list[dict]


def plan_policy_motion(controller, initial_pose, stages, max_stage_ticks):
    """Concatenate primitives without padding. Tick boundaries are zero-based."""
    poses = []
    timing = []
    pose = initial_pose
    for name, command, settle_ticks in stages:
        start = len(poses)
        controller.reset(pose)
        finished = controller.start(command)
        while not finished:
            if len(poses) - start >= max_stage_ticks:
                raise RuntimeError(f"{name} exceeded {max_stage_ticks} motion ticks")
            pose, finished = controller.update()
            poses.append(pose.copy())
        motion_end = len(poses)
        if settle_ticks < 0 or motion_end - start + settle_ticks > max_stage_ticks:
            raise ValueError(f"invalid duration for {name}")
        poses.extend([pose] * settle_ticks)
        timing.append(dict(name=name, kind=command.kind.value, amplitude=command.amplitude,
                           speed_factor=command.speed_factor, start_tick=start,
                           motion_end_tick=motion_end, end_tick=len(poses)))
    return PolicyMotion(np.asarray(poses, dtype=np.float64).reshape(-1, 6), timing)

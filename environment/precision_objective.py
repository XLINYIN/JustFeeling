"""Measured-reset-mass objective, independent of Isaac Lab.

All mass arguments use the same unit. Rewards are evaluated once per complete
Incline/Shake/restore/Roll action, not once per physics frame.
"""
from __future__ import annotations

import math

import torch


def compute_precision_objective(
    mass_before, mass_after, target_mass, initial_mass, timeout,
    *, tolerance=0.02, progress_weight=1.0, step_cost=0.005,
    success_bonus=1.0, precision_bonus=2.0, overshoot_penalty=2.0,
    overshoot_error_weight=1.0, timeout_penalty=2.0,
    timeout_error_weight=1.0, step_drop_limit=0.20, step_drop_weight=2.0,
) -> dict[str, torch.Tensor]:
    """Return exclusive outcomes and process/terminal reward components.

    ``timeout`` is a raw time-limit flag; success and overshoot take priority.
    Failed endpoints have no upper error/reward clipping. A soft per-action
    drop penalty is added on every outcome, including success/overshoot/timeout.
    Its denominator is the fixed reset mass, never the current mass. The raw
    signed mass-change channel (after minus before) remains unclipped.
    """
    parameters = (tolerance, progress_weight, step_cost, success_bonus,
                  precision_bonus, overshoot_penalty, overshoot_error_weight,
                  timeout_penalty, timeout_error_weight, step_drop_limit,
                  step_drop_weight)
    if not all(math.isfinite(float(value)) for value in parameters):
        raise ValueError("precision objective parameters must be finite")
    if not 0.0 < tolerance < 1.0 or any(float(v) < 0 for v in parameters[1:]):
        raise ValueError("require 0 < tolerance < 1 and non-negative reward weights")
    if not 0.0 < step_drop_limit < 1.0:
        raise ValueError("step_drop_limit must be in (0, 1)")
    after = torch.as_tensor(mass_after)
    if not after.is_floating_point():
        after = after.to(torch.float32)
    before, after, target, initial = torch.broadcast_tensors(
        *(torch.as_tensor(value, device=after.device, dtype=after.dtype)
          for value in (mass_before, after, target_mass, initial_mass))
    )
    if any(not bool(torch.isfinite(value).all()) for value in (before, after, target, initial)):
        raise ValueError("mass values must be finite")
    if bool((initial <= 0).any()) or bool((target <= 0).any()):
        raise ValueError("initial and target masses must be positive")
    if bool((before < 0).any()) or bool((after < 0).any()):
        raise ValueError("observed masses must be non-negative")
    timeout_flag = torch.broadcast_to(
        torch.as_tensor(timeout, device=after.device, dtype=torch.bool), after.shape
    )
    error_before = (before - target).abs() / initial
    error_after = (after - target).abs() / initial
    success = error_after < tolerance
    overshoot = (after < target) & ~success
    timed_out = timeout_flag & ~success & ~overshoot
    progress = float(progress_weight) * (error_before - error_after) - float(step_cost)
    terminal = torch.zeros_like(error_after)
    terminal = torch.where(
        success,
        float(success_bonus) + float(precision_bonus) * (1.0 - error_after / tolerance),
        terminal,
    )
    terminal = torch.where(
        overshoot,
        -float(overshoot_penalty)
        - float(overshoot_error_weight) * ((error_after - tolerance) / tolerance),
        terminal,
    )
    terminal = torch.where(
        timed_out,
        -float(timeout_penalty) - float(timeout_error_weight) * error_after / tolerance,
        terminal,
    )
    step_drop_ratio = (before - after) / initial
    step_drop_excess_ratio = (step_drop_ratio - float(step_drop_limit)).clamp_min(0.0)
    step_drop_penalty = -float(step_drop_weight) * step_drop_excess_ratio
    return {
        "error_before": error_before, "error_after": error_after,
        "success": success, "overshoot": overshoot, "timeout": timed_out,
        "reward_progress": progress, "reward_terminal": terminal,
        "reward_step_drop_penalty": step_drop_penalty,
        "step_drop_ratio": step_drop_ratio,
        "step_drop_excess_ratio": step_drop_excess_ratio,
        "reward_total": progress + terminal + step_drop_penalty,
        "mass_change_ratio": (after - before) / initial,
    }

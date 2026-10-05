"""Adjust the amplitude of one endpoint probe using its retained mass ratio."""
from __future__ import annotations

import math

try:
    from .random_probe_generator import (
        INCLINE_MAX_DEG, INCLINE_SPEED_FACTOR,
        SHAKE_MIN_MM, SHAKE_MAX_MM,
        SHAKE_SPEED_MIN_FACTOR, SHAKE_SPEED_MAX_FACTOR,
    )
except ImportError:
    from random_probe_generator import (
        INCLINE_MAX_DEG, INCLINE_SPEED_FACTOR,
        SHAKE_MIN_MM, SHAKE_MAX_MM,
        SHAKE_SPEED_MIN_FACTOR, SHAKE_SPEED_MAX_FACTOR,
    )


def improve_probe_action(
    current_action: dict,
    retention_ratio: float,
    gain: float = 0.3,
    retention_band: tuple[float, float] = (0.2, 0.8),
) -> dict:
    """Return the next action, adjusting amplitude only for extreme feedback.

    retention_ratio is m_after / m_before (0.95 means 95% retained).
    Above the band increase amplitude; below it decrease amplitude; inside
    the band keep amplitude. Adjustment in normalized units is
    gain * (retention_ratio - band_midpoint), clipped to [0, 1].
    Keep the current kind and speed. Accept physical amplitude or normalized
    amplitude; when both are supplied they must agree. Never mutate the input
    or copy the previous measurement into the next action.
    """
    ratio = float(retention_ratio)
    gain = float(gain)
    low, high = map(float, retention_band)
    if not math.isfinite(ratio) or not 0 <= ratio <= 1:
        raise ValueError("retention_ratio must be in [0, 1]")
    if not math.isfinite(gain) or gain <= 0:
        raise ValueError("gain must be positive and finite")
    if not 0 <= low < high <= 1:
        raise ValueError("retention_band must satisfy 0 <= low < high <= 1")
    kind = current_action.get("kind")
    if kind not in ("incline", "shake"):
        raise ValueError("kind must be incline or shake")
    incline = kind == "incline"
    physical_key = "amplitude_deg" if incline else "amplitude_mm"
    minimum = 0.0 if incline else SHAKE_MIN_MM
    span = INCLINE_MAX_DEG if incline else SHAKE_MAX_MM - SHAKE_MIN_MM
    amplitude = current_action.get("amplitude")
    physical = current_action.get(physical_key)
    if physical is not None:
        normalized = (float(physical) - minimum) / span
        if amplitude is not None and not math.isclose(
            float(amplitude), normalized, abs_tol=1e-6, rel_tol=1e-5
        ):
            raise ValueError("physical and normalized amplitude disagree")
        amplitude = normalized
    if amplitude is None or not math.isfinite(float(amplitude)) or not 0 <= float(amplitude) <= 1:
        raise ValueError("provide an amplitude within the trained action range")
    speed_factor = current_action.get("speed_factor")
    speed = current_action.get("speed")
    speed_span = SHAKE_SPEED_MAX_FACTOR - SHAKE_SPEED_MIN_FACTOR
    if speed_factor is None:
        if speed is not None:
            speed_factor = SHAKE_SPEED_MIN_FACTOR + float(speed) * speed_span
        elif incline:
            speed_factor = INCLINE_SPEED_FACTOR
        else:
            raise ValueError("shake requires speed_factor or normalized speed")
    speed_factor = float(speed_factor)
    normalized_speed = (speed_factor - SHAKE_SPEED_MIN_FACTOR) / speed_span
    if not math.isfinite(speed_factor) or not SHAKE_SPEED_MIN_FACTOR <= speed_factor <= SHAKE_SPEED_MAX_FACTOR:
        raise ValueError("speed_factor must be in [0.10, 0.25]")
    if speed is not None and not math.isclose(float(speed), normalized_speed, abs_tol=1e-6):
        raise ValueError("physical and normalized speed disagree")
    if incline and not math.isclose(speed_factor, INCLINE_SPEED_FACTOR, abs_tol=1e-6):
        raise ValueError("incline requires speed_factor=0.15")
    amplitude = float(amplitude)
    if ratio < low or ratio > high:
        amplitude = min(1.0, max(0.0, amplitude + gain * (ratio - (low + high) / 2)))
    result = {
        "kind": kind,
        "amplitude": amplitude,
        "amplitude_deg": minimum + amplitude * span if incline else None,
        "amplitude_mm": minimum + amplitude * span if not incline else None,
        "speed": normalized_speed,
        "speed_factor": speed_factor,
        "requires_refill": True,
        "measure_mass_after_before_reset": True,
    }
    if "probe_index" in current_action:
        result["probe_index"] = int(current_action["probe_index"]) + 1
    return result


def _ratio_from_record(record: dict) -> float:
    if "retention_ratio" in record:
        value = float(record["retention_ratio"])
    elif "retention_percent" in record:
        value = float(record["retention_percent"]) / 100.0
    else:
        before = record.get("mass_before_mg", record.get("mass_before_kg"))
        after = record.get("mass_after_mg", record.get("mass_after_kg"))
        if before is None or after is None or float(before) <= 0:
            raise ValueError("each result needs retention_ratio or before/after mass")
        value = float(after) / float(before)
    if not math.isfinite(value) or not 0 <= value <= 1:
        raise ValueError("each retention result must be in [0, 1] or [0, 100] percent")
    return value


def _action_amplitude_and_speed(action: dict) -> tuple[str, float, float]:
    kind = action.get("kind")
    if kind not in ("incline", "shake"):
        raise ValueError("each action kind must be incline or shake")
    incline = kind == "incline"
    physical_key = "amplitude_deg" if incline else "amplitude_mm"
    minimum = 0.0 if incline else SHAKE_MIN_MM
    span = INCLINE_MAX_DEG if incline else SHAKE_MAX_MM - SHAKE_MIN_MM
    physical = action.get(physical_key)
    amplitude = action.get("amplitude")
    if physical is not None:
        normalized = (float(physical) - minimum) / span
        if amplitude is not None and not math.isclose(
            float(amplitude), normalized, abs_tol=1e-6, rel_tol=1e-5
        ):
            raise ValueError("physical and normalized amplitude disagree")
        amplitude = normalized
    if amplitude is None or not math.isfinite(float(amplitude)) or not 0 <= float(amplitude) <= 1:
        raise ValueError("each action needs an amplitude in [0, 1]")
    speed_factor = action.get("speed_factor")
    if speed_factor is None:
        speed = action.get("speed")
        if speed is None:
            speed_factor = INCLINE_SPEED_FACTOR if incline else None
        else:
            speed_factor = SHAKE_SPEED_MIN_FACTOR + float(speed) * (
                SHAKE_SPEED_MAX_FACTOR - SHAKE_SPEED_MIN_FACTOR
            )
    if speed_factor is None:
        raise ValueError("shake actions need speed_factor or normalized speed")
    speed_factor = float(speed_factor)
    if not SHAKE_SPEED_MIN_FACTOR <= speed_factor <= SHAKE_SPEED_MAX_FACTOR:
        raise ValueError("speed_factor must be in [0.10, 0.25]")
    if incline and not math.isclose(speed_factor, INCLINE_SPEED_FACTOR, abs_tol=1e-6):
        raise ValueError("incline requires speed_factor=0.15")
    return kind, float(amplitude), speed_factor


def _make_action(kind: str, amplitude: float, speed_factor: float, target: float) -> dict:
    amplitude = min(1.0, max(0.0, float(amplitude)))
    incline = kind == "incline"
    if incline:
        physical = amplitude * INCLINE_MAX_DEG
        speed_factor = INCLINE_SPEED_FACTOR
        speed = (speed_factor - SHAKE_SPEED_MIN_FACTOR) / (
            SHAKE_SPEED_MAX_FACTOR - SHAKE_SPEED_MIN_FACTOR
        )
        result = {
            "kind": kind, "amplitude": amplitude,
            "amplitude_deg": physical, "amplitude_mm": None,
            "speed": speed, "speed_factor": speed_factor,
        }
    else:
        speed_factor = min(
            SHAKE_SPEED_MAX_FACTOR,
            max(SHAKE_SPEED_MIN_FACTOR, float(speed_factor)),
        )
        physical = SHAKE_MIN_MM + amplitude * (SHAKE_MAX_MM - SHAKE_MIN_MM)
        speed = (speed_factor - SHAKE_SPEED_MIN_FACTOR) / (
            SHAKE_SPEED_MAX_FACTOR - SHAKE_SPEED_MIN_FACTOR
        )
        result = {
            "kind": kind, "amplitude": amplitude,
            "amplitude_deg": None, "amplitude_mm": physical,
            "speed": speed, "speed_factor": speed_factor,
        }
    result.update({
        "target_retention_ratio": target,
        "requires_refill": True,
        "measure_mass_after_before_reset": True,
    })
    return result


def _interpolate_shake_action(
    points: list[tuple[float, float, float]],
    target: float,
    fallback_amplitude: float,
    fallback_speed_factor: float,
) -> tuple[float, float]:
    """Infer normalized Shake amplitude and physical speed for one target."""
    if not points:
        return fallback_amplitude, fallback_speed_factor

    # Sort by response so adjacent points define a local inverse response
    # curve. Both action coordinates are interpolated together.
    by_ratio = sorted(points, key=lambda point: point[2])
    if len(by_ratio) == 1:
        amplitude, speed_factor, observed = by_ratio[0]
        delta = 0.25 * (observed - target)
        speed = (speed_factor - SHAKE_SPEED_MIN_FACTOR) / (
            SHAKE_SPEED_MAX_FACTOR - SHAKE_SPEED_MIN_FACTOR
        )
        return amplitude + delta, SHAKE_SPEED_MIN_FACTOR + (speed + delta) * (
            SHAKE_SPEED_MAX_FACTOR - SHAKE_SPEED_MIN_FACTOR
        )

    pair = None
    for left, right in zip(by_ratio, by_ratio[1:]):
        if left[2] <= target <= right[2] and right[2] > left[2]:
            pair = (left, right)
            break
    if pair is None:
        pair = by_ratio[:2] if target < by_ratio[0][2] else by_ratio[-2:]

    left, right = pair
    left_ratio, right_ratio = left[2], right[2]
    if right_ratio == left_ratio:
        return (left[0] + right[0]) / 2.0, (left[1] + right[1]) / 2.0

    fraction = (target - left_ratio) / (right_ratio - left_ratio)
    amplitude = left[0] + fraction * (right[0] - left[0])
    speed_factor = left[1] + fraction * (right[1] - left[1])
    return amplitude, speed_factor


def propose_next_probe_action(
    current_action: dict,
    result_history: list[dict],
    bins: int = 5,
) -> dict:
    """Choose the next amplitude from the complete action-result collection.

    Incline uses one response curve at fixed speed 0.15 and only its amplitude
    is interpolated. Shake uses a two-dimensional response surface: amplitude
    and speed are interpolated together from all Shake records.
    A history entry may be a flat endpoint record, for example
    {"kind": "shake", "amplitude_mm": 8, "speed_factor": 0.15,
    "retention_ratio": 0.25}, or an object with separate "action" and
    "result" fields. Retention results are placed into equal target bins in [0.2, 0.8]; the
    least-populated bin is selected and its midpoint is used as the next
    target. A piecewise linear inverse of the observed amplitude-response
    points estimate the next action for that target. With no history, the
    current action is returned. Every returned action remains inside the
    trained physical range.
    """
    if not isinstance(result_history, list):
        raise ValueError("result_history must be a list")
    if not isinstance(bins, int) or bins < 2:
        raise ValueError("bins must be an integer >= 2")
    kind, current_amplitude, speed_factor = _action_amplitude_and_speed(current_action)
    points: list[tuple[float, float, float]] = []
    for entry in result_history:
        if not isinstance(entry, dict):
            raise ValueError("each history entry must be an object")
        action = entry.get("action", entry)
        if not isinstance(action, dict):
            raise ValueError("history action must be an object")
        entry_kind, amplitude, entry_speed = _action_amplitude_and_speed(action)
        if entry_kind != kind:
            raise ValueError("all history entries must have the current kind")
        if kind == "incline" and not math.isclose(
            entry_speed, speed_factor, abs_tol=1e-6
        ):
            raise ValueError("incline history must use speed_factor=0.15")
        # Accept both a flat record and the common ``{"action": ..., "result": ...}``
        # form.  The action stays in the outer record; the measured response
        # may be nested under ``result``.
        result_record = entry.get("result", entry)
        if not isinstance(result_record, dict):
            raise ValueError("history result must be an object")
        points.append((amplitude, entry_speed, _ratio_from_record(result_record)))
    edges = [0.2 + 0.6 * i / bins for i in range(bins + 1)]
    counts = [0] * bins
    for _, _, ratio in points:
        index = min(bins - 1, max(0, int((ratio - 0.2) / 0.6 * bins)))
        if 0.2 <= ratio <= 0.8:
            counts[index] += 1
    target_bin = min(range(bins), key=lambda index: (counts[index], index))
    target = (edges[target_bin] + edges[target_bin + 1]) / 2.0
    if not points:
        return _make_action(kind, current_amplitude, speed_factor, target)
    if kind == "shake":
        amplitude, next_speed = _interpolate_shake_action(
            points, target, current_amplitude, speed_factor
        )
        return _make_action(kind, amplitude, next_speed, target)

    # Incline remains one-dimensional: only angle amplitude changes.
    incline_points = [(amplitude, ratio) for amplitude, _, ratio in points]
    incline_points.sort(key=lambda pair: pair[0])
    candidate = None
    best_gap = float("inf")
    for (left_amp, left_ratio), (right_amp, right_ratio) in zip(
        incline_points, incline_points[1:]
    ):
        if left_ratio == right_ratio:
            continue
        if min(left_ratio, right_ratio) <= target <= max(left_ratio, right_ratio):
            gap = right_amp - left_amp
            if gap < best_gap:
                fraction = (target - left_ratio) / (right_ratio - left_ratio)
                candidate = left_amp + fraction * (right_amp - left_amp)
                best_gap = gap
    if candidate is None:
        if len(points) == 1:
            # A single observation cannot define a slope. Assume that larger
            # amplitude sheds more powder and move cautiously toward the
            # selected target, including when this result is inside the band.
            observed_amplitude, observed_ratio = incline_points[0]
            candidate = observed_amplitude + 0.25 * (observed_ratio - target)
            return _make_action(kind, candidate, speed_factor, target)
        if target > max(ratio for _, ratio in incline_points):
            pair = incline_points[:2]
        elif target < min(ratio for _, ratio in incline_points):
            pair = incline_points[-2:]
        else:
            pair = min(
                zip(incline_points, incline_points[1:]),
                key=lambda pair: min(abs(pair[0][1] - target), abs(pair[1][1] - target)),
            )
        (left_amp, left_ratio), (right_amp, right_ratio) = pair
        if left_ratio != right_ratio and left_amp != right_amp:
            candidate = left_amp + (target - left_ratio) * (right_amp - left_amp) / (right_ratio - left_ratio)
        else:
            candidate = (left_amp + right_amp) / 2.0 + 0.25 * (
                (left_ratio + right_ratio) / 2.0 - target
            )
    return _make_action(kind, candidate, speed_factor, target)

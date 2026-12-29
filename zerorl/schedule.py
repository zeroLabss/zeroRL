import math
from bisect import bisect_right
from collections.abc import Callable, Sequence
from numbers import  Integral, Real
from typing import Literal, TypeAlias


Schedule: TypeAlias = Callable[[float], float]
ScheduleName: TypeAlias = Literal[
        "constant",
        "linear",
        "exponential",
        "cosine",
        "polynomial",
        "step"]
ScheduleSpec: TypeAlias = ScheduleName | Schedule

def _as_finite_float(name: str, value: Real) -> float:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise TypeError(f"{name} must be a real number. got {value!r}")
    result = float(value)
    if not math.isfinite(result):
        raise  ValueError(f"{name} must be finite, got {value!r}")
    return  result

def _as_index(name: str, value: int) -> int:
    """Validate an integer index."""
    if isinstance(value, bool) or not  isinstance(value, Integral):
        raise TypeError(f"{name} must be an integer, got {value!r}")
    return int(value)

def _validate_extrapolate(extrapolate: bool):
    if not isinstance(extrapolate, bool):
        raise TypeError("Extrapolate must be a bool")

def _progress(value: float) -> float:
    """Validate normalized progress."""
    return _as_finite_float("progress", value) #type: ignore

def make_schedule(spec: ScheduleSpec, *, start: float = 1.0,
                  end: float = 0.0, power: float = 2.0, cut: float = 0.5,
                  half_life: float | None = None, extrapolate: bool = False
                  ) ->  Schedule:
    start = _as_finite_float("start", start)
    end = _as_finite_float("end", end)
    match spec:
        case "constant":
            raw = lambda t: start
        case "linear":
            raw = lambda t: start + (end - start) * t
        case "exponential":
            if half_life is not None:
                half_life = _as_finite_float("half_life", half_life)
                if half_life <= 0.0:
                    raise ValueError(f"half_life must be > 0, got {half_life}")
                raw = lambda t: (end + (start - end) * 0.5 ** (t/half_life))
            else:
                if start <= 0.0 or end <= 0.0:
                    raise ValueError(
                        "Exponential endpoint interpolation requires "
                        "start > 0 and end > 0. Use half_life=... for "
                        "a decay toward an asymptotic floor, or "
                        "linear/cosine/polynomial to reach zero.")
        case "cosine":
            raw = lambda t: end + (start - end) * (1.0 + math.cos(math.pi * t)) / 2.0
        case "polynomial":
            raw = lambda t: end + (start - end) * (1.0 - t ) ** power
        case "step":
            c = _as_finite_float("cut", cut)
            if not 0.0 < c <= 1.0:
                raise ValueError(f"cut must be in (0, 1], got {c}")
            raw = lambda t: start if t < c else end
        case _:
            raise ValueError(f"Unknown schedule: {spec!r}")

    if extrapolate: return lambda t: raw(_progress(t))
    return lambda t: raw(min(1.0, max(0.0, _progress(t))))

def piecewise(stops: Sequence[tuple[float, Schedule]], *, extrapolate: bool = False) -> Schedule:
    """Compose schedules over consecutive normalized-progress intervals.

        Each segment is selected by its end-progress boundary. Its global
        progress is then rescaled to [0, 1] before evaluating the segment
        schedule. Boundaries belong to the segment on their right, while
        the final boundary belongs to the last segment.

        By default, progress is clamped to [0, 1]. Set extrapolate=True
        to pass out-of-range progress to the first or last segment.
    """
    _validate_extrapolate(extrapolate)
    if not stops: 
        raise ValueError("Piecewise requires at least one segment")
    segments: list[Schedule]  = []
    ends: list[float] = []
    previous = 0.0
    for index, (stop, segment) in enumerate(stops):
        stop = _as_finite_float(f"stops[{index}].stop", stop)
        if not callable(segment):
            raise TypeError(f"stops[{index}].schedule must be callable")
        if not previous < stop <= 1.0:
            raise ValueError(f"Piecewise stops must be strictly increasing in (0, 1] got {stop}")
        ends.append(stop)
        segments.append(segment)
        previous = stop

    if ends[-1] != 1.0:
        raise ValueError(f"Last stop must be exactly 1.0, got {ends[-1]}")

    boundaries = tuple(ends)
    schedules = tuple(segments)
    starts = (0.0, *boundaries[:-1])
    widths = tuple(stop - start for start, stop in zip(starts, boundaries))

    def schedule(t: float) -> float:
        t = _progress(t)
        if not extrapolate: t = min(1.0, max(0.0, t))
        index = min(bisect_right(boundaries, t), len(schedules) -1)
        local_progress = ((t - starts[index]) / widths[index])
        return schedules[index](local_progress)
    return schedule

def at_step(schedule: Schedule, step: int, total_steps: int) -> float:
    step = _as_index("step", step)
    total_steps = _as_index("total_steps", total_steps)
    if total_steps < 1:
        raise ValueError(f"total_steps must be >= 1, got {total_steps}")
    if step < 0:
        raise ValueError(f"step must be >= 0, got {step}")
    if total_steps == 1:
        if step !=0:
            raise ValueError("step must be 0 when total_steps is 1")
        progress = 0.0
    else:
        progress = step / (total_steps - 1)
    return schedule(progress)

def at_round(schedule: Schedule, round_idx: int, total_rounds: int) -> float:
    round_idx = _as_index("round_idx", round_idx)
    total_rounds = _as_index("total_rounds", total_rounds)
    if total_rounds < 1:
        raise ValueError(f"total_rounds must be >= 1, got {total_rounds}")
    if not 1 <= round_idx <= total_rounds:
        raise ValueError(f"round_idx must be in [1, {total_rounds}], got {round_idx}")
    if total_rounds == 1:
        progress = 0.0
    else:
        progress = (round_idx - 1) / (total_rounds - 1)
    return schedule(progress)

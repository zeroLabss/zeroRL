import math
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
        raise TypeError("extrapolate must be a bool")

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

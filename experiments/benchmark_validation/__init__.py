"""Validate transfer across new naturalistic pools, resampled cases and coupled traffic."""
from hashlib import sha256
import json

# Both prospective pools use the same blind admission protocol.
COUNTS = dict(screen=150, history=600, target=1200)
GATE = dict(min_hits=5, max_hits=24, max_noncollision_offroad=7, max_background=0)


def digest(value):
    return sha256(json.dumps(value, sort_keys=True, allow_nan=False, separators=(",", ":")).encode()).hexdigest()


def require(ok, message):
    if not ok:
        raise ValueError(message)


def payload(*, calls=0, error=0., binary=False, **values):
    require(type(calls) is int and calls >= 0, "Invalid physical cost")
    require(0 <= error < 1e-12, "Numerical audit failed")
    obj = dict(new_physical_calls=calls, nonfinite=0, max_error=float(error), binary_only=binary, **values)
    json.dumps(obj, allow_nan=False)
    return obj

"""Small numeric helpers shared across modules."""

from __future__ import annotations

import dataclasses
import math
from pathlib import Path
from typing import Any

import numpy as np


def evenly_spaced(n: int, k: int) -> list[int]:
    """Return ``k`` indices from ``range(n)`` spread over the full range.

    Always includes the first and last index (for ``k >= 2``); duplicates are
    removed while preserving order.
    """
    if n <= 0:
        return []
    k = max(1, min(k, n))
    if k == 1:
        return [n // 2]
    idx = [int(round(i * (n - 1) / (k - 1))) for i in range(k)]
    return list(dict.fromkeys(idx))


def robust_sigma(values: np.ndarray) -> float:
    """Robust noise scale: 1.4826 * MAD, falling back to std, then to 1.0."""
    arr = np.asarray(values, dtype=np.float64)
    if arr.size == 0:
        return 1.0
    med = float(np.median(arr))
    sigma = 1.4826 * float(np.median(np.abs(arr - med)))
    if sigma <= 1e-12:
        sigma = float(arr.std())
    if sigma <= 1e-12:
        sigma = 1.0
    return sigma


def stretch_to_uint8(image: np.ndarray, low_pct: float = 0.5,
                      high_pct: float = 99.5) -> np.ndarray:
    """Percentile-stretch a float image to uint8 for visualisation."""
    arr = np.asarray(image, dtype=np.float64)
    if arr.size == 0:
        return np.zeros(arr.shape, dtype=np.uint8)
    lo, hi = np.percentile(arr, (low_pct, high_pct))
    if hi - lo <= 1e-12:
        return np.zeros(arr.shape, dtype=np.uint8)
    scaled = np.clip((arr - lo) / (hi - lo), 0.0, 1.0)
    return (scaled * 255.0).astype(np.uint8)


def to_jsonable(obj: Any) -> Any:
    """Recursively convert common types (dataclasses, numpy, Path) to JSON types."""
    if obj is None or isinstance(obj, (bool, int, str)):
        return obj
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, np.floating):
        return to_jsonable(float(obj))
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, np.ndarray):
        return [to_jsonable(v) for v in obj.tolist()]
    if isinstance(obj, dict):
        return {str(k): to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple, set)):
        return [to_jsonable(v) for v in obj]
    if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        return {f.name: to_jsonable(getattr(obj, f.name)) for f in dataclasses.fields(obj)}
    return str(obj)

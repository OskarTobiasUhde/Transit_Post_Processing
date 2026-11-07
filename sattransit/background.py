"""Temporal background model for satellite-free difference imaging."""

from __future__ import annotations

from collections.abc import Callable, Sequence

import numpy as np

AlignedFrameLoader = Callable[[int], np.ndarray]


def build_background(indices: Sequence[int],
                     load_aligned: AlignedFrameLoader) -> np.ndarray:
    """Temporal median of the aligned, z-normalized frames given by ``indices``.

    Because the satellite travels along a line, it occupies any given pixel for
    only a few frames, so the per-pixel temporal median is an (almost)
    satellite-free image of the Sun/Moon background.
    """
    if not indices:
        raise ValueError("build_background: no frame indices given")
    stack = np.stack([load_aligned(i) for i in indices])
    return np.median(stack, axis=0).astype(np.float32, copy=False)

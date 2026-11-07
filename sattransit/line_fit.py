"""Robust straight-line (linear motion) fitting across frames.

A satellite transit is governed by orbital mechanics, so over the ~50 frames
of a transit the satellite moves at (nearly) constant velocity along a
straight line in image coordinates. We model the candidate positions as
``p(t) = (x0 + vx * t, y0 + vy * t)`` with ``t`` the frame index and fit the
model robustly with RANSAC so that spurious detections (cosmic rays, hot
pixels, mis-registration artefacts near the solar/lunar limb, ...) are
rejected as outliers.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np

from .types import Detection, MotionModel


class LineFitError(RuntimeError):
    """Raised when no convincing straight-line trajectory can be fitted."""


def fit_motion(detections: Sequence[Detection], *, tolerance: float = 3.0,
               min_inliers: int = 3, max_iterations: int = 2000,
               rng: np.random.Generator | int | None = None
               ) -> tuple[MotionModel, np.ndarray]:
    """Fit a linear motion model to candidate detections via RANSAC.

    Returns the fitted :class:`MotionModel` and a boolean inlier mask aligned
    with ``detections``.
    """
    n = len(detections)
    if n < 2:
        raise LineFitError("need at least 2 candidate detections to fit a trajectory")
    t = np.array([d.frame_index for d in detections], dtype=np.float64)
    xy = np.array([(d.x, d.y) for d in detections], dtype=np.float64)
    generator = (rng if isinstance(rng, np.random.Generator)
                 else np.random.default_rng(rng))

    best_inliers: np.ndarray | None = None
    best_model: MotionModel | None = None
    best_score = -1
    best_rms = math.inf
    for _ in range(max_iterations):
        i, j = generator.choice(n, size=2, replace=False)
        if t[i] == t[j]:
            continue
        model = _model_from_two_points(t[i], xy[i], t[j], xy[j])
        residuals = _residuals(model, t, xy)
        inliers = residuals <= tolerance
        score = int(inliers.sum())
        if score < 2:
            continue
        rms = float(np.sqrt(np.mean(residuals[inliers] ** 2)))
        if score > best_score or (score == best_score and rms < best_rms):
            best_score, best_rms = score, rms
            best_model, best_inliers = model, inliers
            if score == n:
                break

    if best_model is None or best_inliers is None or best_score < max(2, min_inliers):
        raise LineFitError(
            f"could not fit a straight trajectory: best model had only "
            f"{best_score} inliers (need {min_inliers}). Try increasing "
            f"--line-tolerance, lowering --snr-threshold, or check that the "
            f"input frames really contain a transit.")

    # Refine on inliers (least squares) and re-evaluate the inlier set.
    model, inliers = best_model, best_inliers
    for _ in range(2):
        if inliers.sum() < 2:
            break
        refined = _least_squares(t[inliers], xy[inliers])
        new_inliers = _residuals(refined, t, xy) <= tolerance
        if new_inliers.sum() < 2:
            break
        if np.array_equal(new_inliers, inliers):
            model = refined
            break
        model, inliers = refined, new_inliers
    return model, inliers


def residual_rms(model: MotionModel, detections: Sequence[Detection],
                 inlier_mask: np.ndarray) -> float:
    """RMS distance (pixels) of inlier detections from the model."""
    t = np.array([d.frame_index for d in detections], dtype=np.float64)
    xy = np.array([(d.x, d.y) for d in detections], dtype=np.float64)
    r = _residuals(model, t, xy)
    return float(np.sqrt(np.mean(r[np.asarray(inlier_mask, dtype=bool)] ** 2)))


def _model_from_two_points(t1: float, p1: np.ndarray, t2: float,
                           p2: np.ndarray) -> MotionModel:
    dt = t2 - t1
    vx = (p2[0] - p1[0]) / dt
    vy = (p2[1] - p1[1]) / dt
    return MotionModel(x0=p1[0] - vx * t1, y0=p1[1] - vy * t1, vx=vx, vy=vy)


def _least_squares(t: np.ndarray, xy: np.ndarray) -> MotionModel:
    m = len(t)
    design = np.zeros((2 * m, 4), dtype=np.float64)
    design[:m, 0] = t   # x = vx * t + x0
    design[:m, 2] = 1.0
    design[m:, 1] = t   # y = vy * t + y0
    design[m:, 3] = 1.0
    b = np.concatenate([xy[:, 0], xy[:, 1]])
    solution, *_ = np.linalg.lstsq(design, b, rcond=None)
    vx, vy, x0, y0 = (float(v) for v in solution)
    return MotionModel(x0=x0, y0=y0, vx=vx, vy=vy)


def _residuals(model: MotionModel, t: np.ndarray, xy: np.ndarray) -> np.ndarray:
    px = model.x0 + model.vx * t
    py = model.y0 + model.vy * t
    return np.hypot(px - xy[:, 0], py - xy[:, 1])

"""Background wobble compensation via phase-correlation registration.

The background object (Sun or Moon) is assumed to be locked to a fixed
position in the frame sequence, with small frame-to-frame translations
("wobble") caused by seeing and tracking. We estimate a per-frame translation
against a common reference and resample frames into reference coordinates so
the temporal background model can cancel the background cleanly.
"""

from __future__ import annotations

import logging
from collections.abc import Callable

import cv2
import numpy as np

from .util import evenly_spaced

LOGGER = logging.getLogger(__name__)

FrameLoader = Callable[[int], np.ndarray]


def _hann_window(shape: tuple[int, int]) -> np.ndarray:
    h, w = shape
    return (np.hanning(h)[:, None] * np.hanning(w)[None, :]).astype(np.float32)


def _parabolic_offset(a: float, b: float, c: float) -> float:
    """Sub-pixel offset of a 1-D peak given samples (a, b, c) at (-1, 0, +1)."""
    denom = a - 2.0 * b + c
    if abs(denom) < 1e-12:
        return 0.0
    return float(np.clip(0.5 * (a - c) / denom, -0.5, 0.5))


def phase_correlate(ref: np.ndarray, img: np.ndarray) -> tuple[tuple[float, float], float]:
    """Estimate the translation between ``ref`` and ``img`` (sub-pixel).

    Returns ``((dx, dy), confidence)`` where the images relate as
    ``img[y, x] ~= ref[y - dy, x - dx]``; equivalently, a feature at position
    ``p`` in ``ref`` is found at ``p + (dx, dy)`` in ``img``.
    """
    ref = np.asarray(ref, dtype=np.float32)
    img = np.asarray(img, dtype=np.float32)
    if ref.shape != img.shape:
        raise ValueError(f"phase_correlate: shape mismatch {ref.shape} vs {img.shape}")
    h, w = ref.shape
    window = _hann_window((h, w))
    spec_ref = np.fft.rfft2(ref * window)
    spec_img = np.fft.rfft2(img * window)
    cross = np.conj(spec_ref) * spec_img
    cross = cross / np.maximum(np.abs(cross), 1e-12)
    corr = np.fft.irfft2(cross, s=(h, w))
    iy, ix = np.unravel_index(int(np.argmax(corr)), corr.shape)
    dx = ix + _parabolic_offset(corr[iy, (ix - 1) % w], corr[iy, ix], corr[iy, (ix + 1) % w])
    dy = iy + _parabolic_offset(corr[(iy - 1) % h, ix], corr[iy, ix], corr[(iy + 1) % h, ix])
    if dx > w / 2.0:
        dx -= w
    if dy > h / 2.0:
        dy -= h
    confidence = max(0.0, float(corr[iy, ix]))
    return (float(dx), float(dy)), confidence


def warp_to_reference(frame: np.ndarray,
                      shift: tuple[float, float] | np.ndarray) -> np.ndarray:
    """Resample ``frame`` into reference coordinates.

    Given ``shift = (dx, dy)`` from :func:`phase_correlate`, the returned array
    satisfies ``out[y, x] = frame[y + dy, x + dx]``, which matches the
    reference up to interpolation error.
    """
    frame = np.asarray(frame)
    h, w = frame.shape[:2]
    dx, dy = float(shift[0]), float(shift[1])
    matrix = np.array([[1.0, 0.0, -dx], [0.0, 1.0, -dy]], dtype=np.float64)
    return cv2.warpAffine(frame, matrix, (w, h), flags=cv2.INTER_LINEAR,
                         borderMode=cv2.BORDER_REPLICATE)


def estimate_shifts(load_gray: FrameLoader, n_frames: int,
                    reference_samples: int = 9,
                    min_confidence: float = 0.05) -> tuple[np.ndarray, np.ndarray]:
    """Estimate the translation of every frame relative to a common reference.

    Two passes are used: a satellite-suppressed reference is built first (the
    temporal median of a raw subsample, refined as the median of that subsample
    aligned to it), then every frame is correlated against this reference.

    Individual correlations can fail when the satellite dominates the frame
    (the estimator locks onto the satellite's motion instead of the small
    background wobble).  Because the wobble is physically smooth, such
    outliers are detected (low correlation confidence, or a shift far from
    the robust median) and replaced by linear interpolation between the
    trustworthy neighbouring frames.

    Returns ``(shifts, confidences)`` where ``shifts[i] = (dx, dy)`` maps
    reference coordinates to frame ``i``'s original coordinates
    (``p_frame = p_reference + shift``).
    """
    if n_frames < 1:
        raise ValueError("estimate_shifts: need at least one frame")

    reference = _build_reference(load_gray, n_frames, reference_samples)
    shifts = np.zeros((n_frames, 2), dtype=np.float64)
    confidences = np.zeros(n_frames, dtype=np.float64)
    for i in range(n_frames):
        (dx, dy), conf = phase_correlate(reference, load_gray(i))
        shifts[i] = (dx, dy)
        confidences[i] = conf
        if conf < min_confidence:
            LOGGER.warning("frame %d: low registration confidence (%.3f); "
                           "shift (%.2f, %.2f) may be unreliable", i, conf, dx, dy)
    _repair_outlier_shifts(shifts, confidences, min_confidence)
    return shifts, confidences


def _repair_outlier_shifts(shifts: np.ndarray, confidences: np.ndarray,
                           min_confidence: float, deviation: float = 5.0) -> None:
    """Replace outlier shifts with interpolation between trustworthy frames.

    A shift is an outlier when its confidence is low or when it deviates from
    the robust median by more than ``deviation`` pixels (satellite-lock errors
    are tens of pixels; genuine wobble varies smoothly by a few).
    """
    n = len(shifts)
    if n < 3:
        return
    good = confidences >= min_confidence
    for _ in range(2):  # re-evaluate the median once outliers are removed
        if not good.any():
            return
        med = np.median(shifts[good], axis=0)
        mad = float(np.median(np.abs(shifts[good] - med).max(axis=1))) \
            if good.sum() > 1 else 0.0
        limit = max(deviation, 3.0 * mad)
        good &= np.abs(shifts - med).max(axis=1) <= limit
    if good.all():
        return
    bad_idx = np.flatnonzero(~good)
    LOGGER.warning("repairing unreliable registration shifts for frame(s) %s "
                   "by interpolation", bad_idx.tolist())
    good_idx = np.flatnonzero(good)
    for i in bad_idx:
        left = good_idx[good_idx < i]
        right = good_idx[good_idx > i]
        if len(left) and len(right):
            a, b = left[-1], right[0]
            t = (i - a) / (b - a)
            shifts[i] = (1 - t) * shifts[a] + t * shifts[b]
        elif len(left):
            shifts[i] = shifts[left[-1]]
        elif len(right):
            shifts[i] = shifts[right[0]]
        else:  # nothing trustworthy at all
            shifts[i] = 0.0


def _build_reference(load_gray: FrameLoader, n_frames: int,
                     reference_samples: int) -> np.ndarray:
    """Satellite-free reference for the final correlation pass.

    The initial correlation target is the temporal median of a RAW subsample:
    the satellite travels along a line, so it covers any given pixel in at
    most one subsampled frame and the median suppresses it. Correlating
    against a single satellite-containing frame (e.g. the first frame) is not
    safe: phase correlation normalises every frequency to unit magnitude,
    which strongly weights the satellite's sharp high-frequency edges, and
    the estimator can lock onto the satellite's motion instead of the
    background wobble. The raw median is only blurred by the uncorrected
    wobble - precise enough to align the subsample; the median of the aligned
    frames is then the final, sharp reference.
    """
    if n_frames == 1:
        return load_gray(0)
    indices = evenly_spaced(n_frames, reference_samples)
    raw_median = np.median(np.stack([load_gray(i) for i in indices]),
                           axis=0).astype(np.float32, copy=False)
    aligned = []
    for i in indices:
        shift, _ = phase_correlate(raw_median, load_gray(i))
        aligned.append(warp_to_reference(load_gray(i), shift))
    if len(aligned) == 1:
        return aligned[0]
    return np.median(np.stack(aligned), axis=0).astype(np.float32, copy=False)
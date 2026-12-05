"""Sub-pixel refinement of per-frame satellite positions.

The coarse per-frame positions (ROI-constrained blob detection, or the ROI
centre as fallback) are accurate to a few pixels at best.  For clean
stacking, the crops must be centred on the satellite to sub-pixel accuracy.

Method (per frame, in reference/aligned coordinates):
1. ``|frame - background|`` against the satellite-free temporal-median
   background cancels the Sun/Moon surface, leaving (almost) only the
   satellite.
2. The difference is thresholded at ``k`` times the *global* frame-difference
   noise sigma (window-local estimates would be inflated by the solar/lunar
   limb inside the ROI) and restricted to the user's ROI.
3. The **strongest connected signal cluster** (highest integrated weight) is
   selected and an intensity-weighted centroid of only that cluster is
   computed — unbiased to sub-pixel accuracy, and immune to other signal
   patches that may share the ROI.

Frames where no significant signal is found keep their coarse position; the
guided pipeline's trajectory-consolidation stage (straight-line orbital
motion) corrects those afterwards.
"""

from __future__ import annotations

import logging
from collections.abc import Callable

import cv2
import numpy as np

from .types import Position
from .util import robust_sigma

LOGGER = logging.getLogger(__name__)

# Refinement constants (kept module-level to keep GuidedOptions small).
SMOOTH_SIGMA = 1.0      # px, Gaussian smoothing of the difference image
THRESHOLD_K = 2.5       # centroid threshold in units of the global noise sigma
MIN_SIGNAL_PIXELS = 6   # a window needs at least this many signal pixels
MOVED_PX = 1.0          # movement (px) that counts as "refined", not "confirmed"


def refine_positions(load_aligned_z: Callable[[int], np.ndarray],
                     background: np.ndarray,
                     coarse: dict[int, Position],
                     rois: dict[int, "object"],
                     n_frames: int, *,
                     box_size: int,
                     sigma: float) -> dict[int, tuple[Position, bool, float]]:
    """Refine coarse per-frame positions to sub-pixel accuracy.

    Parameters
    ----------
    load_aligned_z:
        Returns the wobble-compensated, z-normalized frame ``i``.
    background:
        The satellite-free temporal-median background (same coordinates).
    coarse:
        Map frame index -> coarse satellite position (reference coords).
    rois:
        Map frame index -> the user ROI in *reference* coordinates (objects
        with ``.x/.y/.w/.h``).  The centroid is restricted to the ROI so
        background features outside the user's box cannot pull the result.
    box_size:
        Window size for the centroid operation (the crop size).
    sigma:
        Global robust noise sigma of the difference images.

    Returns
    -------
    Map frame index -> ``(position, has_signal, moved_px)`` where
    ``has_signal`` is True when a signal cluster was found (position is
    satellite-derived) and ``moved_px`` is the distance the position was
    moved from its coarse value.
    """
    out: dict[int, tuple[Position, bool, float]] = {}
    for i in range(n_frames):
        pos, has_signal, moved = _refine_one(
            load_aligned_z(i), background, coarse[i], rois[i], box_size, sigma)
        out[i] = (pos, has_signal, moved)
        if has_signal and moved > 0.5:
            LOGGER.debug("frame %d: refined by %.2f px to (%.2f, %.2f)",
                         i, moved, pos[0], pos[1])
    return out


def _refine_one(frame_z: np.ndarray, background: np.ndarray, coarse: Position,
                roi, box_size: int, sigma: float
                ) -> tuple[Position, bool, float]:
    """Strongest-cluster weighted centroid for one frame (reference coords)."""
    h, w = frame_z.shape[:2]
    win = max(8, min(box_size, h, w))
    window, x0, y0 = _cut(np.abs(np.asarray(frame_z, dtype=np.float32)
                                 - np.asarray(background, dtype=np.float32)),
                          coarse, win)

    # Restrict to the user's ROI and threshold at k * global noise sigma.
    xs = np.arange(x0, x0 + window.shape[1])
    ys = np.arange(y0, y0 + window.shape[0])
    mask = ((xs[None, :] >= roi.x) & (xs[None, :] < roi.x + roi.w)
            & (ys[:, None] >= roi.y) & (ys[:, None] < roi.y + roi.h))
    diff = cv2.GaussianBlur(window, (0, 0), SMOOTH_SIGMA)
    weights = np.where(mask, np.maximum(diff - THRESHOLD_K * sigma, 0.0), 0.0)
    if int((weights > 0).sum()) < MIN_SIGNAL_PIXELS:
        return coarse, False, 0.0

    # The difference can contain clutter (surface features, registration
    # residuals).  The satellite is the *strongest connected* signal cluster:
    # pick the connected component with the highest integrated weight and
    # centroid only that component.  This keeps the position unbiased even
    # when other signal patches share the ROI.
    count, labels = cv2.connectedComponents((weights > 0).astype(np.uint8),
                                            connectivity=8)
    totals = np.bincount(labels.ravel(), weights=weights.ravel(),
                         minlength=count)
    totals[0] = 0.0  # background label
    best = int(np.argmax(totals))
    if totals[best] <= 0:
        return coarse, False, 0.0
    ww = np.where(labels == best, weights, 0.0)

    total = float(ww.sum())
    yy, xx = np.mgrid[0:window.shape[0], 0:window.shape[1]]
    pos = (float((ww * xx).sum() / total) + x0,
           float((ww * yy).sum() / total) + y0)
    moved = float(np.hypot(pos[0] - coarse[0], pos[1] - coarse[1]))
    return pos, True, moved


def _cut(arr: np.ndarray, center: Position, size: int
         ) -> tuple[np.ndarray, int, int]:
    """Integer window of ``size`` centred on ``center``, clamped to the frame."""
    h, w = arr.shape[:2]
    x0 = min(max(int(round(center[0] - size / 2.0)), 0), w - size)
    y0 = min(max(int(round(center[1] - size / 2.0)), 0), h - size)
    return arr[y0:y0 + size, x0:x0 + size], x0, y0


def _odd_kernel(k: int) -> int:
    """Largest odd value <= ``k`` (>= 3)."""
    k = max(3, int(k))
    return k if k % 2 == 1 else k - 1


# ---------------------------------------------------------------------- #
# Trajectory consolidation
# ---------------------------------------------------------------------- #
SNAP_WINDOW = 16        # px, integration window for energy and snap centroid
SNAP_MAX_SHIFT = 8.0    # px, clamp for the snap step
ENERGY_KERNEL = 17      # px, max-filter kernel for the energy lookup


def _local_diff(window: np.ndarray, box_size: int) -> np.ndarray | None:
    """Satellite-only difference image of a window (original coordinates).

    The local background is a large median filter (computed on an 8-bit
    copy; ``cv2.medianBlur`` with large kernels requires 8U).  Unlike
    morphological closing/opening, the median is *unbiased*: it follows
    smooth gradients (limb) and keeps surface detail while removing the
    compact satellite.  The result is scaled to 0..255 and smoothed.
    """
    wmax = float(window.max()) if window.size else 0.0
    if wmax <= 1e-12:
        return None
    k = _odd_kernel(min(window.shape[0] - 1, window.shape[1] - 1,
                        max(31, box_size // 2)))
    w8 = np.round(window * (255.0 / wmax)).astype(np.uint8)
    bg8 = cv2.medianBlur(w8, k)
    diff = np.abs(w8.astype(np.float32) - bg8.astype(np.float32))
    return cv2.GaussianBlur(diff, (0, 0), SMOOTH_SIGMA)


def consolidate_position(gray: np.ndarray, roi, model, frame_index: int,
                         box_size: int) -> tuple[Position, float]:
    """Place the satellite in a frame whose own measurement failed.

    The satellite is guaranteed to lie on the fitted trajectory line, and the
    user drew the ROI around it — so two candidate positions exist:

    (a) the uniform-time model prediction ``model.position(frame_index)``;
    (b) the sharpest feature *on the line inside the user's ROI* (1-D peak
        search of the local-background difference along the line).

    The candidate with the higher peak difference energy wins (the satellite
    is the sharpest, highest-contrast compact feature in its neighbourhood).
    The arbitration is robust both to gaps in the frame sequence — where the
    uniform-time model extrapolates wrongly — and to badly drawn boxes, where
    the ROI is in the wrong place.  The winner is snapped with a local
    weighted centroid (clamped to :data:`SNAP_MAX_SHIFT`).

    Returns ``(position, energy)``; ``energy == 0`` means no satellite-like
    signal was found anywhere and the caller should warn.
    """
    h, w = gray.shape[:2]
    win = int(np.clip(max(box_size, np.ceil(max(roi.w, roi.h)) + 8), 8,
                      min(256, h, w)))
    win = min(win, h, w)
    candidate_a = model.position(frame_index)

    # candidate (b): 1-D peak search along the line, restricted to the ROI
    s_roi = ((roi.center[0] - model.x0) * model.vx
             + (roi.center[1] - model.y0) * model.vy) / (model.vx ** 2
                                                         + model.vy ** 2)
    step = abs(model.vx) + abs(model.vy)  # px of line travel per unit time
    ds = (box_size / 2.0 + max(roi.w, roi.h)) / max(step, 1e-9)
    win_b, x0b, y0b = _cut(gray, roi.center, win)
    diff_b = _local_diff(win_b, box_size)
    best_b: Position | None = None
    best_be = 0.0
    maxfilt_b = None
    if diff_b is not None:
        maxfilt_b = cv2.dilate(diff_b, np.ones((ENERGY_KERNEL, ENERGY_KERNEL),
                                               np.uint8))
        for s in np.arange(s_roi - ds, s_roi + ds + 0.5, 1.0):
            px, py = model.position(float(s))
            if not roi.contains(px, py):
                continue
            ix, iy = int(round(px)) - x0b, int(round(py)) - y0b
            if not (0 <= ix < win_b.shape[1] and 0 <= iy < win_b.shape[0]):
                continue
            if maxfilt_b[iy, ix] > best_be:
                best_be = float(maxfilt_b[iy, ix])
                best_b = (float(px), float(py))

    # candidate (a): uniform-time model prediction (may need its own window)
    best_a: Position | None = None
    best_ae = 0.0
    diff_a = maxfilt_a = None
    x0a = y0a = 0
    if 0 <= candidate_a[0] < w and 0 <= candidate_a[1] < h:
        in_b = (diff_b is not None
                and x0b <= candidate_a[0] < x0b + win_b.shape[1]
                and y0b <= candidate_a[1] < y0b + win_b.shape[0])
        if in_b:
            diff_a, maxfilt_a, x0a, y0a = diff_b, maxfilt_b, x0b, y0b
        else:
            win_a, x0a, y0a = _cut(gray, candidate_a, win)
            diff_a = _local_diff(win_a, box_size)
            if diff_a is not None:
                maxfilt_a = cv2.dilate(diff_a,
                                       np.ones((ENERGY_KERNEL, ENERGY_KERNEL),
                                               np.uint8))
        if maxfilt_a is not None:
            ix = int(round(candidate_a[0])) - x0a
            iy = int(round(candidate_a[1])) - y0a
            if 0 <= ix < diff_a.shape[1] and 0 <= iy < diff_a.shape[0]:
                best_ae = float(maxfilt_a[iy, ix])
                best_a = candidate_a

    # arbitration
    if best_a is None and best_b is None:
        return (float(np.clip(candidate_a[0], 0, w - 1)),
                float(np.clip(candidate_a[1], 0, h - 1))), 0.0
    if best_ae >= best_be and best_a is not None:
        winner, energy = best_a, best_ae
        diff, x0, y0, anchor = diff_a, x0a, y0a, best_a
    else:
        winner, energy = best_b, best_be
        diff, x0, y0, anchor = diff_b, x0b, y0b, best_b

    # snap: weighted centroid of the difference in a tight window
    ix = int(round(winner[0])) - x0
    iy = int(round(winner[1])) - y0
    r = SNAP_WINDOW // 2
    ys, ye = max(0, iy - r), min(diff.shape[0], iy + r + 1)
    xs, xe = max(0, ix - r), min(diff.shape[1], ix + r + 1)
    sub = diff[ys:ye, xs:xe]
    ww = np.maximum(sub - THRESHOLD_K * robust_sigma(sub), 0.0) \
        if sub.size else np.zeros((0, 0), np.float32)
    if (ww > 0).sum() >= MIN_SIGNAL_PIXELS:
        yy, xx = np.mgrid[ys:ye, xs:xe]
        total = float(ww.sum())
        pos = (float((ww * xx).sum() / total) + x0,
               float((ww * yy).sum() / total) + y0)
        if np.hypot(pos[0] - anchor[0], pos[1] - anchor[1]) <= SNAP_MAX_SHIFT:
            winner = pos
    return winner, energy

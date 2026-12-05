"""Candidate satellite detection via difference imaging.

After wobble compensation, a moving satellite shows up as a dark (silhouette)
or bright (sunlit) blob in the difference between a frame and the
satellite-free temporal-median background.  Candidate blobs are extracted
with connected components; the requirement that all detections line up on a
straight trajectory is validated later by :mod:`sattransit.line_fit`.

Two entry points exist:

- :class:`BlobDetector` — the difference-imaging engine; ``detect()`` works
  on any (sub)window of aligned, z-normalized frames.
- :func:`detect_in_roi` — the guided-mode helper used by
  :mod:`sattransit.guided`: it restricts the search to a user-drawn ROI and
  returns only the strongest candidate.
"""

from __future__ import annotations

import cv2
import numpy as np

from .types import Detection, Roi
from .util import robust_sigma

__all__ = ["BlobDetector", "detect_in_roi"]


class BlobDetector:
    """Difference-imaging blob detector.

    Parameters
    ----------
    snr_threshold:
        Minimum ``|frame - background|`` in units of the difference image's
        noise sigma for a pixel to be considered part of a candidate.
    min_area, max_area_fraction:
        Bounds on the blob area (in pixels / as a fraction of the analysed
        window).
    max_candidates:
        Keep only the strongest ``max_candidates`` blobs, sorted by peak SNR.
    opening_size:
        Size of the binary opening kernel used to remove single-pixel noise.
    """

    def __init__(self, snr_threshold: float = 5.0, min_area: int = 4,
                 max_area_fraction: float = 0.02, max_candidates: int = 8,
                 opening_size: int = 3) -> None:
        self.snr_threshold = float(snr_threshold)
        self.min_area = int(min_area)
        self.max_area_fraction = float(max_area_fraction)
        self.max_candidates = int(max_candidates)
        self.opening_size = int(opening_size)

    def detect(self, frame_z: np.ndarray, background_z: np.ndarray,
               frame_index: int) -> list[Detection]:
        """Return candidate detections for one (sub)window.

        ``frame_z`` and ``background_z`` must be same-shaped arrays (e.g. the
        wobble-compensated, z-normalized frame and the temporal-median
        background, or ROI slices thereof).  Coordinates are relative to the
        given arrays.
        """
        diff = (np.asarray(frame_z, dtype=np.float32)
                - np.asarray(background_z, dtype=np.float32))
        absdiff = np.abs(diff)
        sigma = robust_sigma(diff)
        mask = (absdiff > self.snr_threshold * sigma).astype(np.uint8)
        if not mask.any():
            return []
        if self.opening_size > 1:
            kernel = np.ones((self.opening_size, self.opening_size), np.uint8)
            mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
            if not mask.any():
                return []
        count, labels, stats, centroids = cv2.connectedComponentsWithStats(
            mask, connectivity=8)
        max_area = self.max_area_fraction * mask.size
        out: list[Detection] = []
        for i in range(1, count):
            x, y, w, h, area = (int(v) for v in stats[i])
            if area < self.min_area or area > max_area:
                continue
            member = labels == i
            snrs = absdiff[member] / sigma
            out.append(Detection(
                frame_index=frame_index,
                x=float(centroids[i][0]),
                y=float(centroids[i][1]),
                area=area,
                peak_snr=float(snrs.max()),
                mean_snr=float(snrs.mean()),
                signed_contrast=float(diff[member].mean()),
                bbox=(x, y, w, h),
            ))
        out.sort(key=lambda d: d.peak_snr, reverse=True)
        return out[: self.max_candidates]


def detect_in_roi(frame_z: np.ndarray, background_z: np.ndarray, roi: Roi,
                  frame_index: int, *, snr_threshold: float = 5.0,
                  min_area: int = 4, max_area_fraction: float = 0.5,
                  opening_size: int = 3,
                  sigma: float | None = None) -> Detection | None:
    """Detect the strongest candidate blob inside a user-drawn ROI.

    Runs :class:`BlobDetector` on the rectangle ``roi`` (reference/aligned
    coordinates) and reports coordinates back in full-frame pixels.  This is
    the guided-mode detector: the user's bounding box prevents background
    features outside the ROI from producing candidates.  Only the *strongest*
    candidate is returned (the satellite is, by construction of the ROI, the
    only object of interest); ``None`` if nothing significant is found.

    ``max_area_fraction`` bounds the blob area as a fraction of the ROI
    window (a blob covering most of the ROI is more likely a mis-drawn box
    than a satellite and is rejected).

    ``sigma`` optionally overrides the noise sigma estimated from the ROI
    window itself.  Pass the *global* frame-difference sigma here when the
    ROI contains the solar/lunar limb: the limb's strong gradients would
    otherwise inflate the window-local sigma and hide the satellite.
    """
    frame_z = np.asarray(frame_z, dtype=np.float32)
    background_z = np.asarray(background_z, dtype=np.float32)
    h, w = frame_z.shape[:2]
    # Clamp the ROI to the frame; ignore degenerate windows.
    x0 = max(0, int(round(roi.x)))
    y0 = max(0, int(round(roi.y)))
    x1 = min(w, int(round(roi.x + roi.w)))
    y1 = min(h, int(round(roi.y + roi.h)))
    if x1 - x0 < 2 or y1 - y0 < 2:
        return None

    diff = frame_z[y0:y1, x0:x1] - background_z[y0:y1, x0:x1]
    absdiff = np.abs(diff)
    win_sigma = robust_sigma(diff)
    # A limb inside the ROI would inflate the window-local sigma and hide
    # the satellite; blending with the global frame-difference sigma (when
    # provided) keeps the threshold meaningful.  The window sigma remains a
    # floor so pathological windows cannot become hyper-sensitive.
    sigma_eff = win_sigma if sigma is None else max(float(sigma), 0.35 * win_sigma)
    mask = (absdiff > snr_threshold * sigma_eff).astype(np.uint8)
    if not mask.any():
        return None
    if opening_size > 1:
        kernel = np.ones((opening_size, opening_size), np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
        if not mask.any():
            return None

    count, labels, stats, centroids = cv2.connectedComponentsWithStats(
        mask, connectivity=8)
    max_area = max(min_area + 1, max_area_fraction * mask.size)
    best: Detection | None = None
    for i in range(1, count):
        x, y, bw, bh, area = (int(v) for v in stats[i])
        if area < min_area or area > max_area:
            continue
        member = labels == i
        snrs = absdiff[member] / sigma_eff
        det = Detection(
            frame_index=frame_index,
            x=float(centroids[i][0]) + x0,  # back to full-frame coordinates
            y=float(centroids[i][1]) + y0,
            area=area,
            peak_snr=float(snrs.max()),
            mean_snr=float(snrs.mean()),
            signed_contrast=float(diff[member].mean()),
            bbox=(x + x0, y + y0, bw, bh),
        )
        if best is None or det.peak_snr > best.peak_snr:
            best = det
    return best

"""Candidate satellite detection.

The bundled :class:`BlobDetector` uses temporal difference imaging: after
wobble compensation, a moving satellite shows up as a dark (silhouette) or
bright (sunlit) blob in the difference between a frame and the satellite-free
temporal-median background. Candidate blobs are extracted with connected
components; the requirement that all detections line up on a straight
trajectory is enforced later by :mod:`sattransit.line_fit`.

This module is also the extension point for *learned* detectors: implement
``detect()`` and register the class in :data:`DETECTOR_REGISTRY` to make it
selectable via ``--detector``.
"""

from __future__ import annotations

from typing import Protocol, runtime_checkable

import cv2
import numpy as np

from .types import Detection
from .util import robust_sigma


@runtime_checkable
class Detector(Protocol):
    """Interface for per-frame candidate detectors."""

    def detect(self, frame_z: np.ndarray, background_z: np.ndarray,
               frame_index: int) -> list[Detection]:
        """Return candidate detections for the given z-normalized frame.

        ``frame_z`` is the wobble-compensated, z-normalized frame;
        ``background_z`` is the temporal-median background in the same units.
        Coordinates must be in reference (aligned) pixels so that the
        trajectory fit stays valid.
        """
        ...


class BlobDetector:
    """Difference-imaging blob detector.

    Parameters
    ----------
    snr_threshold:
        Minimum ``|frame - background|`` in units of the difference image's
        noise sigma for a pixel to be considered part of a candidate.
    min_area, max_area_fraction:
        Bounds on the blob area (in pixels / as a fraction of the frame).
    max_candidates:
        Keep only the strongest candidates per frame.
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


class LearningDetector:
    """Placeholder for a learned (e.g. CNN / YOLO) satellite detector.

    Not bundled: to plug one in, implement :class:`Detector`, add the class to
    :data:`DETECTOR_REGISTRY` under a new name and select it with
    ``--detector <name>``.
    """

    def __init__(self, *args, **kwargs) -> None:  # pragma: no cover
        raise NotImplementedError(
            "No learned detector is bundled with sattransit yet; see the "
            "LearningDetector docstring for how to add one.")


DETECTOR_REGISTRY: dict[str, type] = {
    "blob": BlobDetector,
}


def make_detector(name: str, **kwargs) -> Detector:
    """Instantiate a detector by registry name."""
    try:
        cls = DETECTOR_REGISTRY[name]
    except KeyError:
        known = ", ".join(sorted(DETECTOR_REGISTRY))
        raise ValueError(f"unknown detector {name!r}; available: {known}") from None
    return cls(**kwargs)

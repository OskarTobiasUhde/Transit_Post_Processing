"""Shared data structures for sattransit."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

Position = tuple[float, float]


@dataclass(frozen=True)
class Detection:
    """A candidate satellite detection in *reference* (background-aligned) coordinates.

    ``x`` is the column and ``y`` the row of the blob centroid, in pixels of
    the registered (wobble-compensated) frame.
    """

    frame_index: int
    x: float
    y: float
    area: int
    peak_snr: float
    mean_snr: float
    signed_contrast: float  # < 0: dark silhouette, > 0: sunlit / bright
    bbox: tuple[int, int, int, int]  # (x, y, width, height)

    @property
    def position(self) -> Position:
        return (self.x, self.y)


@dataclass(frozen=True)
class MotionModel:
    """Linear satellite motion across the frame sequence.

    Position at frame index ``t`` is ``(x0 + vx * t, y0 + vy * t)``; this is
    the straight-line / constant-velocity constraint that separates a real
    transit from spurious detections.
    """

    x0: float
    y0: float
    vx: float
    vy: float

    def position(self, t: float) -> Position:
        return (self.x0 + self.vx * t, self.y0 + self.vy * t)

    def speed(self) -> float:
        return math.hypot(self.vx, self.vy)


@dataclass(frozen=True)
class Roi:
    """A user-drawn rectangular region of interest in original image pixels.

    ``(x, y)`` is the top-left corner; ``w``/``h`` the width/height. The GUI
    stores one ROI per input frame; the guided pipeline uses it to constrain
    the automatic satellite detection to the neighbourhood the user marked.
    """

    x: float
    y: float
    w: float
    h: float

    @property
    def center(self) -> Position:
        return (self.x + self.w / 2.0, self.y + self.h / 2.0)

    def contains(self, px: float, py: float) -> bool:
        """True if point ``(px, py)`` lies inside the rectangle."""
        return self.x <= px < self.x + self.w and self.y <= py < self.y + self.h

    def shifted(self, dx: float, dy: float) -> "Roi":
        """Return the ROI translated by ``(dx, dy)`` (e.g. into reference coords)."""
        return Roi(self.x + dx, self.y + dy, self.w, self.h)


@dataclass
class GuidedFrameResult:
    """Per-frame outcome of the guided pipeline."""

    index: int
    path: Path
    roi: Roi
    position: Position  # satellite position in this frame's ORIGINAL coordinates
    position_source: str  # "detection" | "roi-centre"
    detection: Detection | None = None
    inlier: bool = False  # detection lies on the fitted trajectory (if any)
    crop_path: Path | None = None


@dataclass
class GuidedReport:
    """Everything worth knowing about one guided processing run."""

    frames: list[Path]
    rois: dict[int, Roi]
    output_dir: Path
    results: list[GuidedFrameResult]
    detections: list[Detection]
    inlier_mask: list[bool]  # per frame: position lies on the fitted trajectory
    model: MotionModel | None
    rms_residual: float | None
    shifts: list[Position]
    warnings: list[str] = field(default_factory=list)
    options: dict[str, Any] = field(default_factory=dict)

    @property
    def n_written(self) -> int:
        return sum(1 for r in self.results if r.crop_path is not None)

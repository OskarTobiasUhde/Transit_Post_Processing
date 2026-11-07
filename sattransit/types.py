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


@dataclass
class FrameResult:
    """Per-frame outcome of the pipeline."""

    index: int
    path: Path
    shift: Position  # (dx, dy): reference -> this frame's original coordinates
    position: Position  # satellite position in this frame's ORIGINAL coordinates
    position_source: str  # "detection" | "model" | "model-extrapolated"
    chosen_detection: Detection | None = None
    crop_path: Path | None = None

    @property
    def has_detection(self) -> bool:
        return self.chosen_detection is not None


@dataclass
class PipelineReport:
    """Everything worth knowing about one pipeline run."""

    input_dir: Path
    output_dir: Path
    n_frames: int
    model: MotionModel | None
    rms_residual: float | None
    detections: list[Detection]
    inlier_mask: list[bool]
    frames: list[FrameResult]
    shifts: list[Position]
    options: dict[str, Any] = field(default_factory=dict)

    @property
    def n_inliers(self) -> int:
        return sum(self.inlier_mask)

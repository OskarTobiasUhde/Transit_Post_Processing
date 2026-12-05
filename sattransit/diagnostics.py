"""Human-readable diagnostics: overview image, trail image, JSON report."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from ._version import __version__
from .types import Detection, MotionModel
from .util import stretch_to_uint8, to_jsonable


def write_diagnostics(output_dir: Path, background: np.ndarray,
                      trail: np.ndarray | None, detections: list[Detection],
                      inlier_mask: list[bool] | np.ndarray,
                      model: MotionModel | None, n_frames: int) -> None:
    """Write ``_overview.png`` and ``_trail.png`` into ``output_dir``."""
    overview = cv2.cvtColor(stretch_to_uint8(background), cv2.COLOR_GRAY2BGR)
    mask = np.asarray(inlier_mask, dtype=bool)
    for det, is_inlier in zip(detections, mask):
        color = (0, 220, 0) if is_inlier else (160, 160, 160)
        center = (int(round(det.x)), int(round(det.y)))
        cv2.circle(overview, center, 8, color, 1)
        if is_inlier:
            _draw_cross(overview, center, color)
            cv2.putText(overview, str(det.frame_index), (center[0] + 10, center[1] - 8),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1)
    # fitted trajectory, extended slightly beyond the observed frame range
    if model is not None:
        p_start = model.position(-0.1 * n_frames - 1.0)
        p_end = model.position(1.1 * n_frames + 1.0)
        cv2.line(overview, _int_point(p_start), _int_point(p_end), (0, 0, 255), 1)
    cv2.imwrite(str(output_dir / "_overview.png"), overview)
    if trail is not None:
        cv2.imwrite(str(output_dir / "_trail.png"), stretch_to_uint8(trail))


def _draw_cross(img: np.ndarray, center: tuple[int, int],
                color: tuple[int, int, int]) -> None:
    x, y = center
    cv2.line(img, (x - 4, y), (x + 4, y), color, 1)
    cv2.line(img, (x, y - 4), (x, y + 4), color, 1)


def _int_point(p: tuple[float, float]) -> tuple[int, int]:
    return (int(round(p[0])), int(round(p[1])))


def write_report_json(path: Path, report: Any) -> None:
    """Write the processing report as pretty-printed JSON."""
    payload = {"tool": "sattransit", "version": __version__,
               "report": to_jsonable(report)}
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2)

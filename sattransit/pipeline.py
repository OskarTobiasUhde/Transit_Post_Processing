"""End-to-end processing pipeline.

Stages
------
1. Discover input TIFF frames (natural filename order = time order).
2. Estimate per-frame background wobble (phase correlation) and resample all
   frames into a common reference frame.
3. Build a satellite-free temporal-median background.
4. Detect candidate blobs per frame via difference imaging.
5. Fit a straight-line (constant-velocity) trajectory through all candidates
   with RANSAC, rejecting outliers.
6. Cut same-size crops centred on the satellite out of the ORIGINAL frames
   (positions mapped back through the registration shift) and write them as
   TIFFs, plus diagnostics and a JSON report.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .background import build_background
from .detection import make_detector
from .diagnostics import write_diagnostics, write_report_json
from .image_io import (ImageIOError, crop_box, find_tiff_frames, load_frame,
                       save_crop, to_grayscale, znormalize)
from .line_fit import fit_motion, residual_rms
from .registration import estimate_shifts, warp_to_reference
from .types import Detection, FrameResult, PipelineReport
from .util import evenly_spaced

LOGGER = logging.getLogger(__name__)

POSITION_SOURCES = ("hybrid", "model")
PADDING_MODES = ("reflect", "edge", "zero")


class PipelineError(RuntimeError):
    """Raised when the pipeline cannot produce a result."""


@dataclass
class PipelineOptions:
    """All knobs of the processing pipeline (see the CLI for descriptions)."""

    box_size: int = 128
    frame_pattern: str = "*"
    detector: str = "blob"
    snr_threshold: float = 5.0
    min_area: int = 4
    max_area_fraction: float = 0.02
    max_candidates_per_frame: int = 8
    opening_size: int = 3
    line_tolerance: float = 3.0
    min_inliers: int | None = None
    ransac_iterations: int = 2000
    background_samples: int = 15
    reference_samples: int = 9
    registration: bool = True
    position_source: str = "hybrid"
    padding_mode: str = "reflect"
    only_detected: bool = False
    diagnostics: bool = True
    min_speed: float = 0.05
    min_frames: int = 5
    seed: int | None = None

    def __post_init__(self) -> None:
        if self.box_size < 1:
            raise ValueError("box_size must be >= 1")
        if self.snr_threshold <= 0:
            raise ValueError("snr_threshold must be > 0")
        if self.min_area < 1:
            raise ValueError("min_area must be >= 1")
        if self.line_tolerance <= 0:
            raise ValueError("line_tolerance must be > 0")
        if self.background_samples < 3:
            raise ValueError("background_samples must be >= 3")
        if self.reference_samples < 1:
            raise ValueError("reference_samples must be >= 1")
        if self.ransac_iterations < 1:
            raise ValueError("ransac_iterations must be >= 1")
        if self.position_source not in POSITION_SOURCES:
            raise ValueError(f"position_source must be one of {POSITION_SOURCES}")
        if self.padding_mode not in PADDING_MODES:
            raise ValueError(f"padding_mode must be one of {PADDING_MODES}")
        if self.min_frames < 2:
            raise ValueError("min_frames must be >= 2")


def run(input_dir: Path | str, output_dir: Path | str,
        options: PipelineOptions | None = None) -> PipelineReport:
    """Process a folder of transit TIFF frames; returns the full report."""
    opts = options or PipelineOptions()
    input_dir = Path(input_dir)
    output_dir = Path(output_dir)

    frames = find_tiff_frames(input_dir, opts.frame_pattern)
    n = len(frames)
    if n < opts.min_frames:
        raise PipelineError(
            f"need at least {opts.min_frames} frames for a robust background and "
            f"trajectory fit, found {n} in {input_dir}")
    _warn_duplicate_stems(frames)
    output_dir.mkdir(parents=True, exist_ok=True)
    LOGGER.info("processing %d frames from %s", n, input_dir)

    def load_gray(i: int) -> np.ndarray:
        return to_grayscale(load_frame(frames[i]))

    # --- background wobble compensation ----------------------------------
    if opts.registration:
        LOGGER.info("estimating background wobble (phase correlation)...")
        shifts, _ = estimate_shifts(load_gray, n, opts.reference_samples)
    else:
        LOGGER.info("registration disabled; assuming a perfectly locked background")
        shifts = np.zeros((n, 2), dtype=np.float64)

    # --- satellite-free background model -----------------------------------
    bg_indices = evenly_spaced(n, opts.background_samples)
    LOGGER.info("building temporal-median background from frames %s", bg_indices)

    def load_aligned_z(i: int) -> np.ndarray:
        return warp_to_reference(znormalize(load_gray(i)), shifts[i])

    background = build_background(bg_indices, load_aligned_z)

    # --- candidate detection -------------------------------------------------
    detector = make_detector(opts.detector, snr_threshold=opts.snr_threshold,
                             min_area=opts.min_area,
                             max_area_fraction=opts.max_area_fraction,
                             max_candidates=opts.max_candidates_per_frame,
                             opening_size=opts.opening_size)
    detections: list[Detection] = []
    trail: np.ndarray | None = None
    for i in range(n):
        frame_z = load_aligned_z(i)
        found = detector.detect(frame_z, background, frame_index=i)
        detections.extend(found)
        if opts.diagnostics:
            diff = np.abs(frame_z - background)
            trail = diff if trail is None else np.maximum(trail, diff)
        LOGGER.debug("frame %d: %d candidate(s)", i, len(found))
    if not detections:
        raise PipelineError("no candidate objects detected in any frame; try "
                            "lowering --snr-threshold or --min-area")
    LOGGER.info("detected %d candidates across all frames", len(detections))

    # --- robust straight-line trajectory fit ---------------------------------
    min_inliers = (opts.min_inliers if opts.min_inliers is not None
                  else max(3, math.ceil(0.15 * n)))
    LOGGER.info("fitting straight-line trajectory (RANSAC, %d iterations)...",
                opts.ransac_iterations)
    model, inlier_mask = fit_motion(
        detections, tolerance=opts.line_tolerance, min_inliers=min_inliers,
        max_iterations=opts.ransac_iterations, rng=opts.seed)
    speed = model.speed()
    if speed < opts.min_speed:
        raise PipelineError(
            f"fitted trajectory is stationary (speed {speed:.3f} px/frame); this "
            f"is unlikely to be a satellite transit. Lower --min-speed to "
            f"override, or inspect the diagnostics for bad detections.")
    rms = residual_rms(model, detections, inlier_mask)
    LOGGER.info("trajectory: start (%.1f, %.1f), velocity (%.2f, %.2f) px/frame, "
                "%d/%d inliers, RMS %.2f px", model.x0, model.y0, model.vx,
                model.vy, int(np.asarray(inlier_mask).sum()), len(detections), rms)

    # --- per-frame satellite positions (in original frame coordinates) -------
    inlier_times = [d.frame_index for d, ok in zip(detections, inlier_mask) if ok]
    t_min, t_max = min(inlier_times), max(inlier_times)
    best_inlier_by_frame: dict[int, Detection] = {}
    for det, ok in zip(detections, inlier_mask):
        if not ok:
            continue
        cur = best_inlier_by_frame.get(det.frame_index)
        if cur is None or det.peak_snr > cur.peak_snr:
            best_inlier_by_frame[det.frame_index] = det

    results: list[FrameResult] = []
    for i, path in enumerate(frames):
        det = best_inlier_by_frame.get(i)
        if det is not None and opts.position_source == "hybrid":
            ref_pos = (det.x, det.y)
            source = "detection"
        else:
            ref_pos = model.position(i)
            source = "model" if t_min <= i <= t_max else "model-extrapolated"
        pos = (ref_pos[0] + shifts[i][0], ref_pos[1] + shifts[i][1])
        results.append(FrameResult(index=i, path=path,
                                   shift=(float(shifts[i][0]), float(shifts[i][1])),
                                   position=(float(pos[0]), float(pos[1])),
                                   position_source=source, chosen_detection=det))

    # --- same-size crops from the ORIGINAL frames ----------------------------
    written = 0
    for res in results:
        if opts.only_detected and res.chosen_detection is None:
            LOGGER.debug("frame %d: skipped (no inlier detection)", res.index)
            continue
        image = load_frame(res.path)
        try:
            crop = crop_box(image, res.position[0], res.position[1], opts.box_size,
                            opts.padding_mode)
        except ImageIOError as exc:
            LOGGER.warning("frame %d: %s; no crop written", res.index, exc)
            continue
        crop_path = output_dir / (res.path.stem + ".tiff")
        save_crop(crop_path, crop)
        res.crop_path = crop_path
        written += 1
    LOGGER.info("wrote %d/%d crops to %s", written, n, output_dir)

    report = PipelineReport(
        input_dir=input_dir, output_dir=output_dir, n_frames=n, model=model,
        rms_residual=rms, detections=detections,
        inlier_mask=[bool(v) for v in inlier_mask], frames=results,
        shifts=[(float(s[0]), float(s[1])) for s in shifts],
        options=dict(vars(opts)))

    if opts.diagnostics:
        write_diagnostics(output_dir, background, trail, detections,
                          report.inlier_mask, model, n)
        write_report_json(output_dir / "_report.json", report)
        LOGGER.info("diagnostics written to %s (_overview.png, _trail.png, _report.json)",
                    output_dir)
    return report


def _warn_duplicate_stems(frames: list[Path]) -> None:
    seen: set[str] = set()
    for f in frames:
        if f.stem in seen:
            LOGGER.warning("duplicate file stem %r: output crops would overwrite "
                           "each other", f.stem)
        seen.add(f.stem)

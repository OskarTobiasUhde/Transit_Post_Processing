"""Guided (ROI-based) end-to-end processing pipeline.

Unlike a fully automatic pipeline, this variant receives a *user-drawn
bounding box* (ROI) for every input frame.  The ROI restricts where the
automatic detection may look, which prevents background features of the
Sun/Moon from being mistaken for the transiting satellite.

Stages
------
1. Validate the input: one ROI per frame, in GUI (list) order.
2. Estimate per-frame background wobble (phase correlation) and resample all
   frames into a common reference frame.
3. Build a satellite-free temporal-median background.
4. For every frame, detect the strongest candidate blob *inside the ROI*
   (difference imaging, see :func:`sattransit.detection.detect_in_roi`);
   the ROI centre is the fallback.  The noise sigma is estimated globally so
   the solar/lunar limb inside an ROI cannot hide the satellite.
5. **Sub-pixel refinement** (:mod:`sattransit.refinement`): on the
   background-suppressed difference image, the strongest connected signal
   cluster inside the user's ROI is located and an intensity-weighted
   centroid pins the satellite to sub-pixel accuracy.  Thresholds use the
   *global* frame-difference noise sigma, so the solar/lunar limb inside an
   ROI cannot hide a faint satellite.
6. **Trajectory consolidation**: the satellite must move along a straight
   line at constant velocity.  A RANSAC fit through the satellite-derived
   positions replaces off-line outliers and ROI-centre fallbacks with the
   model prediction ("model" positions), giving every frame a trustworthy,
   mutually consistent satellite position.
7. Map the per-frame positions back to original frame coordinates and cut
   same-size crops (default 128x128) centred on the satellite out of the
   ORIGINAL frames with sub-pixel accuracy, writing them as TIFFs plus
   diagnostics and a JSON report.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np

from .background import build_background
from .detection import detect_in_roi
from .diagnostics import write_diagnostics, write_report_json
from .image_io import (ImageIOError, crop_box, crop_box_subpixel, load_frame,
                       save_crop, to_grayscale, znormalize)
from .line_fit import LineFitError, fit_motion, residual_rms
from .refinement import MOVED_PX, consolidate_position, refine_positions
from .registration import estimate_shifts, warp_to_reference
from .types import Detection, GuidedFrameResult, GuidedReport, MotionModel, Roi
from .util import evenly_spaced, robust_sigma

LOGGER = logging.getLogger(__name__)

PADDING_MODES = ("reflect", "edge", "zero")


class GuidedError(RuntimeError):
    """Raised when the guided pipeline cannot produce a result."""


@dataclass
class GuidedOptions:
    """All knobs of the guided processing pipeline."""

    box_size: int = 128
    snr_threshold: float = 4.0
    min_area: int = 4
    max_area_fraction: float = 0.5
    opening_size: int = 3
    line_tolerance: float = 3.0
    registration: bool = True
    reference_samples: int = 9
    background_samples: int = 15
    padding_mode: str = "reflect"
    refine: bool = True       # sub-pixel refinement of the positions
    subpixel: bool = True     # cut crops with sub-pixel interpolation
    diagnostics: bool = True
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
        if self.background_samples < 1:
            raise ValueError("background_samples must be >= 1")
        if self.reference_samples < 1:
            raise ValueError("reference_samples must be >= 1")
        if self.padding_mode not in PADDING_MODES:
            raise ValueError(f"padding_mode must be one of {PADDING_MODES}")


def run_guided(frames: Sequence[Path], rois: Mapping[int, Roi],
               output_dir: Path | str,
               options: GuidedOptions | None = None) -> GuidedReport:
    """Process GUI-selected frames with user ROIs; returns the full report.

    ``frames`` is the ordered list of input images (GUI list order = time
    order); ``rois`` maps the frame's index in that list to the bounding box
    the user drew.  Crops are written to ``output_dir/<stem>.tiff``.
    """
    opts = options or GuidedOptions()
    frames = [Path(p) for p in frames]
    n = len(frames)
    if n == 0:
        raise GuidedError("no input frames selected")
    missing = [i for i in range(n) if i not in rois]
    if missing:
        raise GuidedError(
            f"no bounding box drawn for frame(s) {missing}; draw a box for "
            f"every frame before processing")
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    _warn_duplicate_stems(frames)
    warnings: list[str] = []
    if n < 3:
        msg = (f"only {n} frame(s) given; the background model and trajectory "
               f"check work best with >= 3 frames")
        LOGGER.warning(msg)
        warnings.append(msg)
    LOGGER.info("processing %d guided frames", n)

    # Load all frames once as float32 grayscale (photometric values).
    grays: list[np.ndarray] = []
    for i, path in enumerate(frames):
        try:
            grays.append(to_grayscale(load_frame(path)))
        except ImageIOError as exc:
            raise GuidedError(f"frame {i} ({path.name}): {exc}") from exc

    # --- background wobble compensation ----------------------------------
    if opts.registration and n > 1:
        LOGGER.info("estimating background wobble (phase correlation)...")
        shifts, _ = estimate_shifts(
            lambda i: grays[i], n, opts.reference_samples)
    else:
        shifts = np.zeros((n, 2), dtype=np.float64)

    def load_aligned_z(i: int) -> np.ndarray:
        return warp_to_reference(znormalize(grays[i]), shifts[i])

    # --- satellite-free background model -----------------------------------
    bg_indices = evenly_spaced(n, opts.background_samples)
    LOGGER.info("building temporal-median background from frames %s", bg_indices)
    background = build_background(bg_indices, load_aligned_z)

    # --- difference images and global noise sigma ---------------------------
    # The limb-free noise level of the full frame is the right reference for
    # thresholds; a ROI containing the solar limb would otherwise inflate a
    # window-local estimate and hide faint satellites.
    diffs = [np.abs(load_aligned_z(i) - background) for i in range(n)]
    sigma = float(np.median([robust_sigma(d) for d in diffs]))
    trail: np.ndarray | None = None
    if opts.diagnostics:
        for d in diffs:
            trail = d if trail is None else np.maximum(trail, d)

    # --- ROI-constrained candidate detection --------------------------------
    rois_ref = {i: rois[i].shifted(-shifts[i][0], -shifts[i][1])
                for i in range(n)}
    detections: list[Detection] = []
    det_by_frame: dict[int, Detection] = {}
    coarse: dict[int, tuple[float, float]] = {}
    for i in range(n):
        det = detect_in_roi(load_aligned_z(i), background, rois_ref[i],
                            frame_index=i, snr_threshold=opts.snr_threshold,
                            min_area=opts.min_area,
                            max_area_fraction=opts.max_area_fraction,
                            opening_size=opts.opening_size, sigma=sigma)
        coarse[i] = rois_ref[i].center  # fallback seed, reference coords
        if det is not None:
            detections.append(det)
            det_by_frame[i] = det
            coarse[i] = (det.x, det.y)
            LOGGER.debug("frame %d: candidate at (%.1f, %.1f)", i, det.x, det.y)

    # --- sub-pixel refinement (strongest-cluster centroid) -------------------
    if opts.refine:
        LOGGER.info("refining satellite positions to sub-pixel accuracy...")
        refined = refine_positions(load_aligned_z, background, coarse,
                                   rois_ref, n, box_size=opts.box_size,
                                   sigma=sigma)
    else:
        refined = {i: (coarse[i], det_by_frame.get(i) is not None, 0.0)
                   for i in range(n)}

    final_pos: dict[int, tuple[float, float]] = {}
    source_by_frame: dict[int, str] = {}
    for i in range(n):
        pos, has_signal, moved = refined[i]
        det = det_by_frame.get(i)
        if det is not None and moved <= MOVED_PX:
            source = "detection"       # blob position confirmed by refinement
        elif has_signal:
            source = "refined"         # sub-pixel refinement located it
        else:
            source = "roi-centre"      # no satellite signal found at all
        final_pos[i] = pos
        source_by_frame[i] = source
    n_refined = sum(1 for s in source_by_frame.values() if s == "refined")
    LOGGER.info("positions: %d detection, %d refined, %d roi-centre",
                sum(1 for s in source_by_frame.values() if s == "detection"),
                n_refined,
                sum(1 for s in source_by_frame.values() if s == "roi-centre"))

    # --- trajectory consolidation (advisory prior, strong safety net) --------
    # The satellite moves along a straight line at constant velocity.  The
    # fit runs in ORIGINAL frame coordinates: satellite-derived positions map
    # there self-consistently (detection position + the frame's own shift),
    # so a broken registration shift cannot bias them -- only the smooth
    # wobble (±1-2 px) remains, well inside the line tolerance.  Positions
    # that fly off the line -- and plain ROI-centre fallbacks -- are replaced
    # by the model prediction ("model" positions), which repairs frames where
    # background features inside the ROI fooled the centroid.
    pos_orig = {i: (final_pos[i][0] + shifts[i][0],
                    final_pos[i][1] + shifts[i][1]) for i in range(n)}
    fit_indices = [i for i in range(n)
                   if source_by_frame[i] in ("detection", "refined")]
    fit_dets = [Detection(frame_index=i, x=pos_orig[i][0], y=pos_orig[i][1],
                          area=0, peak_snr=0.0, mean_snr=0.0,
                          signed_contrast=0.0, bbox=(0, 0, 0, 0))
                for i in fit_indices]
    model: MotionModel | None = None
    inlier_mask: np.ndarray = np.zeros(len(fit_dets), dtype=bool)
    rms: float | None = None
    if len(fit_dets) >= 3:
        min_inliers = max(3, math.ceil(0.4 * len(fit_dets)))
        try:
            model, inlier_mask = fit_motion(
                fit_dets, tolerance=opts.line_tolerance,
                min_inliers=min_inliers, rng=opts.seed)
            rms = residual_rms(model, fit_dets, inlier_mask)
            LOGGER.info("trajectory check: %d/%d positions on a straight "
                        "line, RMS %.2f px", int(inlier_mask.sum()),
                        len(fit_dets), rms)
        except LineFitError as exc:
            msg = f"trajectory validation skipped: {exc}"
            LOGGER.warning(msg)
            warnings.append(msg)
    consolidated: list[int] = []
    mild_offline: list[int] = []
    no_signal: list[int] = []
    if model is not None and len(fit_dets) \
            and float(np.mean(inlier_mask)) >= 0.5:
        inlier_by_frame = {det.frame_index: bool(ok)
                           for det, ok in zip(fit_dets, inlier_mask)}
        # only GROSS off-line positions are re-placed; mild deviations
        # (wobble-level) keep their measured position and are reported
        consolidate_min = max(2.0 * opts.line_tolerance, 8.0)
        for i in range(n):
            if source_by_frame[i] == "roi-centre":
                pos, energy = consolidate_position(
                    grays[i], rois[i], model, i, opts.box_size)
                pos_orig[i] = pos
                source_by_frame[i] = "model"
                consolidated.append(i)
                if energy <= 0:
                    no_signal.append(i)
            elif source_by_frame[i] in ("detection", "refined") \
                    and not inlier_by_frame.get(i, False):
                resid_i = math.hypot(model.position(i)[0] - pos_orig[i][0],
                                     model.position(i)[1] - pos_orig[i][1])
                if resid_i > consolidate_min:
                    pos, energy = consolidate_position(
                        grays[i], rois[i], model, i, opts.box_size)
                    pos_orig[i] = pos
                    source_by_frame[i] = "model"
                    consolidated.append(i)
                    if energy <= 0:
                        no_signal.append(i)
                else:
                    mild_offline.append(i)
        if consolidated:
            msg = (f"frame(s) {consolidated} consolidated to the fitted "
                   f"trajectory (position was off-line or had no signal)")
            LOGGER.warning(msg)
            warnings.append(msg)
        if no_signal:
            msg = (f"frame(s) {no_signal}: no satellite-like signal found; "
                   f"verify these frames")
            LOGGER.warning(msg)
            warnings.append(msg)
        # final residuals of the consolidated position set
        resid = np.asarray([
            math.hypot(model.position(i)[0] - pos_orig[i][0],
                       model.position(i)[1] - pos_orig[i][1])
            for i in range(n)])
        inlier_all = resid <= opts.line_tolerance
        rms = float(np.sqrt(np.mean(resid[inlier_all] ** 2))) \
            if inlier_all.any() else rms
    else:
        inlier_by_frame = {det.frame_index: bool(ok)
                           for det, ok in zip(fit_dets, inlier_mask)}
        if model is not None:
            msg = ("trajectory fit unreliable (fewer than half of the "
                   "satellite-derived positions lie on a straight line); "
                   "positions kept as measured")
            LOGGER.warning(msg)
            warnings.append(msg)
    outlier_frames = [i for i in fit_indices
                      if source_by_frame[i] != "model"
                      and not inlier_by_frame.get(i, False)]
    if outlier_frames:
        msg = (f"positions in frame(s) {outlier_frames} lie off the fitted "
               f"straight-line trajectory; check these ROIs")
        LOGGER.warning(msg)
        warnings.append(msg)
    if mild_offline:
        msg = (f"frame(s) {mild_offline}: position slightly off the fitted "
               f"trajectory (kept as measured); check these ROIs")
        LOGGER.warning(msg)
        warnings.append(msg)
    roi_centre_frames = [i for i in range(n)
                         if source_by_frame[i] == "roi-centre"]
    if roi_centre_frames:
        msg = (f"frame(s) {roi_centre_frames}: no significant object found "
               f"inside the ROI; the ROI centre is used as the satellite "
               f"position")
        LOGGER.warning(msg)
        warnings.append(msg)

    # --- sub-pixel-accurate crops from the ORIGINAL frames -------------------
    # pos_orig holds original-frame coordinates (self-consistent for
    # satellite-derived positions and model-consolidated ones alike).
    results: list[GuidedFrameResult] = []
    written = 0
    for i, path in enumerate(frames):
        pos = pos_orig[i]
        res = GuidedFrameResult(
            index=i, path=path, roi=rois[i],
            position=(float(pos[0]), float(pos[1])),
            position_source=source_by_frame[i], detection=det_by_frame.get(i),
            inlier=inlier_by_frame.get(i, False))
        try:
            image = load_frame(path)  # native dtype / channels for the crop
            if opts.subpixel:
                crop = crop_box_subpixel(image, pos[0], pos[1],
                                         opts.box_size, opts.padding_mode)
            else:
                crop = crop_box(image, pos[0], pos[1],
                                opts.box_size, opts.padding_mode)
            crop_path = output_dir / (path.stem + ".tiff")
            save_crop(crop_path, crop)
            res.crop_path = crop_path
            written += 1
        except ImageIOError as exc:
            msg = f"frame {i}: {exc}; no crop written"
            LOGGER.warning(msg)
            warnings.append(msg)
        results.append(res)
    LOGGER.info("wrote %d/%d crops to %s", written, n, output_dir)

    report = GuidedReport(
        frames=frames, rois=dict(rois), output_dir=output_dir, results=results,
        detections=detections,
        inlier_mask=[bool(inlier_by_frame.get(i, False)) for i in range(n)],
        model=model,
        rms_residual=rms,
        shifts=[(float(s[0]), float(s[1])) for s in shifts],
        warnings=warnings, options=dict(vars(opts)))

    if opts.diagnostics:
        # The overview background is in reference coordinates; draw the final
        # positions converted per-frame with a least-squares display line
        # (model-consolidated frames plot at their frame's shift — a
        # wobble-level approximation that is fine for a diagnostic).
        t = np.arange(n, dtype=np.float64)
        px = np.array([pos_orig[i][0] - shifts[i][0] for i in range(n)])
        py = np.array([pos_orig[i][1] - shifts[i][1] for i in range(n)])
        design = np.zeros((2 * n, 4))
        design[:n, 0] = t; design[:n, 2] = 1.0
        design[n:, 1] = t; design[n:, 3] = 1.0
        (vx, vy, x0, y0), *_ = np.linalg.lstsq(design,
                                               np.concatenate([px, py]),
                                               rcond=None)
        display_model = MotionModel(x0=float(x0), y0=float(y0),
                                    vx=float(vx), vy=float(vy))
        display_dets = [Detection(frame_index=i, x=float(px[i]), y=float(py[i]),
                                  area=0, peak_snr=0.0, mean_snr=0.0,
                                  signed_contrast=0.0, bbox=(0, 0, 0, 0))
                        for i in range(n)]
        display_mask = [bool(inlier_by_frame.get(i, False)) for i in range(n)]
        write_diagnostics(output_dir, background, trail, display_dets,
                          display_mask, display_model, n)
        write_report_json(output_dir / "_report.json", report)
        LOGGER.info("diagnostics written to %s (_overview.png, _trail.png, "
                    "_report.json)", output_dir)
    return report


def _warn_duplicate_stems(frames: list[Path]) -> None:
    seen: set[str] = set()
    for f in frames:
        if f.stem in seen:
            LOGGER.warning("duplicate file stem %r: output crops would "
                           "overwrite each other", f.stem)
        seen.add(f.stem)

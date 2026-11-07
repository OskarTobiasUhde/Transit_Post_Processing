"""Command-line interface for sattransit."""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

from ._version import __version__
from .detection import DETECTOR_REGISTRY
from .image_io import ImageIOError
from .line_fit import LineFitError
from .pipeline import PipelineError, PipelineOptions, run

LOGGER = logging.getLogger("sattransit")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="sattransit",
        description=(
            "Detect a satellite transiting the Sun or Moon across a sequence of "
            "TIFF frames and export same-size TIFF crops with the satellite "
            "centred. Detection is validated by requiring all satellite "
            "positions to fall on a straight (constant-velocity) trajectory."),
        epilog=(
            "examples:\n"
            "  sattransit captures/ output/ --box-size 128\n"
            "  python -m sattransit captures/ output/ --snr-threshold 4 --verbose\n"),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("input_dir", type=Path,
                        help="folder containing the input TIFF frames")
    parser.add_argument("output_dir", type=Path,
                        help="folder the cropped TIFF frames are written to")
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")

    group = parser.add_argument_group("input / output")
    group.add_argument("--frame-pattern", default="*", metavar="GLOB",
                       help="fnmatch pattern to select frame filenames (default: *)")
    group.add_argument("--box-size", type=int, default=128, metavar="PX",
                       help="edge length of the square output crops (default: 128)")
    group.add_argument("--padding-mode", choices=("reflect", "edge", "zero"),
                       default="reflect",
                       help="how to fill crops that stick out over the image edge")
    group.add_argument("--only-detected", action="store_true",
                       help="write crops only for frames with an inlier detection")

    group = parser.add_argument_group("detection")
    group.add_argument("--detector", default="blob", choices=sorted(DETECTOR_REGISTRY),
                       help="candidate detector implementation")
    group.add_argument("--snr-threshold", type=float, default=5.0, metavar="SIGMA",
                       help="difference-image SNR required for candidate pixels")
    group.add_argument("--min-area", type=int, default=4, metavar="PX",
                       help="minimum candidate blob area in pixels")
    group.add_argument("--max-area-fraction", type=float, default=0.02, metavar="FRAC",
                       help="maximum blob area as a fraction of the frame")
    group.add_argument("--max-candidates", type=int, default=8, metavar="N",
                       help="maximum candidates kept per frame")

    group = parser.add_argument_group("trajectory")
    group.add_argument("--line-tolerance", type=float, default=3.0, metavar="PX",
                       help="max distance from the fitted line to count as inlier")
    group.add_argument("--min-inliers", type=int, default=None, metavar="N",
                       help="minimum inlier detections (default: max(3, 15%% of frames))")
    group.add_argument("--ransac-iterations", type=int, default=2000, metavar="N",
                       help="RANSAC iterations for the trajectory fit")
    group.add_argument("--min-speed", type=float, default=0.05, metavar="PX",
                       help="minimum fitted satellite speed in px/frame")
    group.add_argument("--position-source", choices=("hybrid", "model"),
                       default="hybrid",
                       help="centre crops on the measured detection when available "
                            "(hybrid) or always on the model prediction")

    group = parser.add_argument_group("background / registration")
    group.add_argument("--no-registration", action="store_true",
                       help="skip background wobble compensation")
    group.add_argument("--background-samples", type=int, default=15, metavar="N",
                       help="frames sampled for the temporal-median background")
    group.add_argument("--reference-samples", type=int, default=9, metavar="N",
                       help="frames sampled for the registration reference")
    group.add_argument("--opening-size", type=int, default=3, metavar="PX",
                       help="binary opening kernel size for candidate masks")

    group = parser.add_argument_group("misc")
    group.add_argument("--no-diagnostics", action="store_true",
                       help="skip _overview.png / _trail.png / _report.json")
    group.add_argument("--seed", type=int, default=None,
                       help="RNG seed for the RANSAC trajectory fit")
    group.add_argument("-v", "--verbose", action="store_true", help="verbose logging")
    return parser


def main(argv: list[str] | None = None) -> int:
    """CLI entry point; returns the process exit code."""
    args = build_parser().parse_args(argv)
    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO,
                        format="%(levelname)-8s %(message)s")
    options = PipelineOptions(
        box_size=args.box_size,
        frame_pattern=args.frame_pattern,
        detector=args.detector,
        snr_threshold=args.snr_threshold,
        min_area=args.min_area,
        max_area_fraction=args.max_area_fraction,
        max_candidates_per_frame=args.max_candidates,
        opening_size=args.opening_size,
        line_tolerance=args.line_tolerance,
        min_inliers=args.min_inliers,
        ransac_iterations=args.ransac_iterations,
        background_samples=args.background_samples,
        reference_samples=args.reference_samples,
        registration=not args.no_registration,
        position_source=args.position_source,
        padding_mode=args.padding_mode,
        only_detected=args.only_detected,
        diagnostics=not args.no_diagnostics,
        min_speed=args.min_speed,
        seed=args.seed,
    )
    try:
        report = run(args.input_dir, args.output_dir, options)
    except (PipelineError, ImageIOError, LineFitError, ValueError) as exc:
        LOGGER.error("%s", exc)
        return 2
    n_cropped = sum(1 for f in report.frames if f.crop_path is not None)
    LOGGER.info("done: %d crops in %s", n_cropped, report.output_dir)
    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())

"""sattransit - GUI-assisted satellite transit detection and cropping for Sun/Moon imaging."""

from ._version import __version__
from .guided import GuidedError, GuidedOptions, GuidedReport, run_guided
from .image_io import ImageIOError
from .line_fit import LineFitError
from .types import Detection, GuidedFrameResult, MotionModel, Roi

__all__ = [
    "Detection", "GuidedError", "GuidedFrameResult", "GuidedOptions",
    "GuidedReport", "ImageIOError", "LineFitError", "MotionModel", "Roi",
    "run_guided", "__version__",
]

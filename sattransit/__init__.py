"""sattransit - satellite transit detection and cropping for Sun/Moon imaging."""

from ._version import __version__
from .image_io import ImageIOError
from .line_fit import LineFitError
from .pipeline import PipelineError, PipelineOptions, PipelineReport, run
from .types import Detection, FrameResult, MotionModel

__all__ = [
    "Detection", "FrameResult", "ImageIOError", "LineFitError", "MotionModel",
    "PipelineError", "PipelineOptions", "PipelineReport", "run", "__version__",
]
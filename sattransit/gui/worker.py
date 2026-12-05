"""Background-thread worker that runs the guided pipeline off the GUI thread."""

from __future__ import annotations

import logging
from pathlib import Path

from PyQt5.QtCore import QThread, pyqtSignal

from ..guided import GuidedOptions, run_guided
from ..types import Roi

LOGGER = logging.getLogger(__name__)


class ProcessWorker(QThread):
    """Runs :func:`sattransit.guided.run_guided` in a worker thread.

    Signals
    -------
    finished_ok
        Emitted with the :class:`~sattransit.types.GuidedReport` on success.
    failed
        Emitted with a human-readable error message on failure.
    """

    finished_ok = pyqtSignal(object)
    failed = pyqtSignal(str)

    def __init__(self, frames: list[Path], rois: dict[int, Roi],
                 output_dir: Path, options: GuidedOptions,
                 parent=None) -> None:
        super().__init__(parent)
        self._frames = frames
        self._rois = rois
        self._output_dir = output_dir
        self._options = options

    def run(self) -> None:  # executed on the worker thread
        try:
            report = run_guided(self._frames, self._rois, self._output_dir,
                                self._options)
        except Exception as exc:  # noqa: BLE001 - surfaced to the GUI
            LOGGER.exception("guided processing failed")
            self.failed.emit(str(exc))
            return
        self.finished_ok.emit(report)

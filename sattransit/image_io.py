"""TIFF frame discovery, loading, cropping and saving."""

from __future__ import annotations

import fnmatch
import logging
import re
from pathlib import Path

import cv2
import numpy as np
import tifffile

from .util import robust_sigma

LOGGER = logging.getLogger(__name__)

TIFF_SUFFIXES = {".tif", ".tiff"}

_PADDING_MODES = {"reflect": "reflect", "edge": "edge", "zero": "constant"}


class ImageIOError(RuntimeError):
    """Raised when frames cannot be found, read or written."""


def find_tiff_frames(input_dir: Path | str, pattern: str = "*") -> list[Path]:
    """Return TIFF frames from ``input_dir`` in natural (chronological) order.

    ``pattern`` is an fnmatch-style filter applied to the file names.
    """
    directory = Path(input_dir)
    if not directory.is_dir():
        raise ImageIOError(f"input folder does not exist: {directory}")
    frames = sorted(
        (p for p in directory.iterdir()
         if p.is_file() and p.suffix.lower() in TIFF_SUFFIXES
         and fnmatch.fnmatch(p.name, pattern)),
        key=_natural_key,
    )
    if not frames:
        raise ImageIOError(f"no TIFF frames matching {pattern!r} found in {directory}")
    return frames


def _natural_key(path: Path) -> list:
    """Sort key so that e.g. ``frame_2`` sorts before ``frame_10``."""
    return [int(tok) if tok.isdigit() else tok.lower()
            for tok in re.split(r"(\d+)", path.name)]


def load_frame(path: Path) -> np.ndarray:
    """Load a TIFF frame, preserving its native dtype and channel layout.

    Returns a 2-D ``(H, W)`` array or a 3-D ``(H, W, C)`` colour array. The
    layout heuristic assumes channels-last when the last axis has length
    1/3/4, otherwise a leading axis of length 1 is treated as a single page and
    other leading axes as TIFF pages (first page is used).
    """
    try:
        arr = np.asarray(tifffile.imread(path))
    except Exception as exc:  # pragma: no cover - depends on broken files
        raise ImageIOError(f"failed to read {path.name}: {exc}") from exc
    return _normalize_layout(arr, path)


def _normalize_layout(arr: np.ndarray, path: Path) -> np.ndarray:
    if arr.ndim == 2:
        return arr
    if arr.ndim == 3:
        if arr.shape[2] in (1, 3, 4):  # (H, W, C)
            return arr[..., 0] if arr.shape[2] == 1 else arr
        if arr.shape[0] == 1:  # single page (1, H, W)
            return arr[0]
        if arr.shape[0] in (3, 4) and arr.shape[1] > 4 and arr.shape[2] > 4:
            return np.moveaxis(arr, 0, -1)  # (C, H, W)
        LOGGER.debug("%s: multi-page TIFF with shape %s, using first page",
                     path.name, arr.shape)
        return arr[0]
    raise ImageIOError(f"{path.name}: unsupported frame shape {arr.shape}")


def to_grayscale(frame: np.ndarray) -> np.ndarray:
    """Convert a loaded frame to a float32 grayscale image (photometric values)."""
    arr = np.asarray(frame)
    if arr.ndim == 3:
        if arr.shape[-1] == 1:
            arr = arr[..., 0]
        else:
            arr = arr[..., :3].astype(np.float32).mean(axis=-1)
    return arr.astype(np.float32, copy=False)


def znormalize(gray: np.ndarray) -> np.ndarray:
    """Robustly z-score a grayscale frame: ``(x - median) / sigma``."""
    arr = np.asarray(gray, dtype=np.float32)
    if arr.size == 0:
        return arr
    med = float(np.median(arr))
    return (arr - med) / robust_sigma(arr)


def crop_box(image: np.ndarray, cx: float, cy: float, size: int,
             padding_mode: str = "reflect") -> np.ndarray:
    """Cut a ``size`` x ``size`` window centred on ``(cx, cy)``, padding at borders.

    Works for 2-D ``(H, W)`` and 3-D ``(H, W, C)`` images. ``padding_mode`` is
    one of ``reflect`` (mirror), ``edge`` (repeat edge pixel) or ``zero``.
    """
    image = np.asarray(image)
    if image.ndim not in (2, 3):
        raise ImageIOError(f"crop_box: unsupported image shape {image.shape}")
    if size < 1:
        raise ImageIOError(f"crop_box: invalid box size {size}")
    if padding_mode not in _PADDING_MODES:
        raise ImageIOError(f"crop_box: unknown padding mode {padding_mode!r}")
    h, w = image.shape[0], image.shape[1]
    x0 = int(round(cx - size / 2.0))
    y0 = int(round(cy - size / 2.0))
    x1, y1 = x0 + size, y0 + size
    pad_left, pad_right = max(0, -x0), max(0, x1 - w)
    pad_top, pad_bottom = max(0, -y0), max(0, y1 - h)
    xs, xe = max(0, x0), min(w, x1)
    ys, ye = max(0, y0), min(h, y1)
    if xe <= xs or ye <= ys:
        raise ImageIOError(
            f"crop_box: a {size}x{size} box centred on ({cx:.1f}, {cy:.1f}) does "
            f"not intersect the {h}x{w} image")
    if image.ndim == 3:
        crop = image[ys:ye, xs:xe, :]
        pads = ((pad_top, pad_bottom), (pad_left, pad_right), (0, 0))
    else:
        crop = image[ys:ye, xs:xe]
        pads = ((pad_top, pad_bottom), (pad_left, pad_right))
    if pad_top or pad_bottom or pad_left or pad_right:
        crop = np.pad(crop, pads, mode=_PADDING_MODES[padding_mode])
    return crop


def crop_box_subpixel(image: np.ndarray, cx: float, cy: float, size: int,
                      padding_mode: str = "reflect") -> np.ndarray:
    """Cut a ``size`` x ``size`` window centred on ``(cx, cy)`` with sub-pixel
    accuracy.

    Unlike :func:`crop_box` (which rounds to integer pixels and therefore
    discards sub-pixel position information), the fractional part of the
    centre position is applied via bilinear interpolation (``cv2.warpAffine``),
    so the point ``(cx, cy)`` lands exactly on the centre of the output patch
    at ``((size-1)/2, (size-1)/2)``.  Border handling matches
    :func:`crop_box` (``reflect`` / ``edge`` / ``zero``).
    """
    image = np.asarray(image)
    if image.ndim not in (2, 3):
        raise ImageIOError(f"crop_box_subpixel: unsupported image shape {image.shape}")
    if size < 1:
        raise ImageIOError(f"crop_box_subpixel: invalid box size {size}")
    if padding_mode not in _PADDING_MODES:
        raise ImageIOError(f"crop_box_subpixel: unknown padding mode {padding_mode!r}")
    # cv2.warpAffine treats M as the FORWARD map (src -> dst) and inverts it
    # internally: dst(x, y) = src(M^-1(x, y)).  We want the source point
    # (cx, cy) to land on the dst centre ((size-1)/2, (size-1)/2), hence the
    # translation (size-1)/2 - (cx, cy).
    matrix = np.array([[1.0, 0.0, (size - 1) / 2.0 - cx],
                       [0.0, 1.0, (size - 1) / 2.0 - cy]], dtype=np.float64)
    border = {"reflect": cv2.BORDER_REFLECT_101,
              "edge": cv2.BORDER_REPLICATE,
              "zero": cv2.BORDER_CONSTANT}[padding_mode]
    return cv2.warpAffine(image, matrix, (size, size),
                          flags=cv2.INTER_LINEAR, borderMode=border)


def save_crop(path: Path, crop: np.ndarray) -> None:
    """Write a crop as TIFF, preserving the native dtype."""
    try:
        tifffile.imwrite(path, np.ascontiguousarray(crop))
    except Exception as exc:  # pragma: no cover
        raise ImageIOError(f"failed to write {path}: {exc}") from exc

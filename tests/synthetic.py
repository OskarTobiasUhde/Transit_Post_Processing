"""Synthetic transit data generators for tests."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import tifffile

from sattransit.types import Detection


def make_background(height: int = 240, width: int = 320, seed: int = 0) -> np.ndarray:
    """A structured, satellite-free Sun/Moon-like background in [0, 1]."""
    rng = np.random.default_rng(seed)
    y, x = np.mgrid[0:height, 0:width].astype(np.float32)
    img = 0.6 + 0.15 * np.sin(x / 37.0) * np.cos(y / 53.0)
    for _ in range(40):
        cx, cy = rng.uniform(0, width), rng.uniform(0, height)
        r = rng.uniform(5, 25)
        amp = rng.uniform(-0.2, 0.2)
        img = img + amp * np.exp(-(((x - cx) ** 2 + (y - cy) ** 2) / (2 * r * r)))
    return np.clip(img, 0.0, 1.0).astype(np.float32)


def add_satellite(image: np.ndarray, cx: float, cy: float, size: int = 9,
                  contrast: float = -0.5) -> np.ndarray:
    """Stamp a square satellite blob centred on (cx, cy) (contrast < 0: dark)."""
    out = image.copy()
    x0 = int(round(cx - size / 2.0))
    y0 = int(round(cy - size / 2.0))
    xs, xe = max(0, x0), min(out.shape[1], x0 + size)
    ys, ye = max(0, y0), min(out.shape[0], y0 + size)
    out[ys:ye, xs:xe] = np.clip(out[ys:ye, xs:xe] + contrast, 0.0, 1.0)
    return out


def make_detection(frame_index: int, x: float, y: float) -> Detection:
    """Convenience constructor for line-fit tests."""
    return Detection(frame_index=frame_index, x=x, y=y, area=9, peak_snr=10.0,
                     mean_snr=8.0, signed_contrast=-5.0, bbox=(0, 0, 9, 9))


def make_transit_frames(directory: Path, n_frames: int = 14, height: int = 240,
                        width: int = 320, start=(30.0, 40.0),
                        velocity=(18.0, 7.0), wobble: float = 0.0,
                        noise: float = 0.01,
                        flash_blob_at: tuple[float, float] | None = None,
                        dtype: np.dtype = np.dtype(np.uint8), seed: int = 3
                        ) -> list[tuple[float, float]]:
    """Write a synthetic transit as TIFF frames; returns true satellite positions.

    The background wobbles by up to ``wobble`` pixels between frames
    (deterministic, sub-pixel); the satellite follows an exact straight line at
    ``start + velocity * t``. ``flash_blob_at`` optionally stamps a spurious
    bright blob at a fixed position in every third frame to test outlier
    rejection.
    """
    directory.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    bg = make_background(height, width, seed=11)
    dt = np.dtype(dtype)  # accept both types (np.uint16) and np.dtype instances
    scale = float(np.iinfo(dt).max) if dt.kind == "u" else 255.0
    truth = []
    for i in range(n_frames):
        if wobble:
            dx = wobble * np.sin(0.7 * i + 0.3)
            dy = wobble * np.cos(0.9 * i + 1.1)
        else:
            dx = dy = 0.0
        matrix = np.array([[1.0, 0.0, -dx], [0.0, 1.0, -dy]], dtype=np.float64)
        frame = cv2.warpAffine(bg, matrix, (width, height),
                               flags=cv2.INTER_LINEAR,
                               borderMode=cv2.BORDER_REFLECT)
        cx, cy = start[0] + velocity[0] * i, start[1] + velocity[1] * i
        frame = add_satellite(frame, cx, cy)
        if flash_blob_at is not None and i % 3 == 0:
            frame = add_satellite(frame, flash_blob_at[0], flash_blob_at[1],
                                  size=7, contrast=+0.4)
        frame = np.clip(frame + rng.normal(0.0, noise, frame.shape), 0.0, 1.0)
        tifffile.imwrite(directory / f"frame_{i:03d}.tif",
                         (frame * scale).round().astype(dtype))
        truth.append((cx, cy))
    return truth

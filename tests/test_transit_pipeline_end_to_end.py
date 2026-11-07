"""End-to-end tests over synthetic TIFF transit sequences."""

from __future__ import annotations

import numpy as np

from sattransit.image_io import load_frame
from sattransit.pipeline import PipelineOptions, run
from tests.synthetic import make_transit_frames

TOLERANCE_PX = 2.0


def test_end_to_end_dark_satellite_with_wobble(tmp_path):
    frames_dir = tmp_path / "in"
    out_dir = tmp_path / "out"
    truth = make_transit_frames(frames_dir, n_frames=14, wobble=1.3, seed=7)
    report = run(frames_dir, out_dir, PipelineOptions(box_size=64, seed=11))

    assert report.model is not None
    assert len(report.frames) == 14
    assert len(sorted(out_dir.glob("frame_*.tiff"))) == 14
    for res in report.frames:
        tx, ty = truth[res.index]
        assert abs(res.position[0] - tx) <= TOLERANCE_PX
        assert abs(res.position[1] - ty) <= TOLERANCE_PX

    first = load_frame(out_dir / "frame_000.tiff")
    assert first.shape == (64, 64)
    ys, xs = np.unravel_index(int(np.argmin(first)), first.shape)
    assert abs(xs - 31.5) <= 10 and abs(ys - 31.5) <= 10  # satellite near centre
    assert (out_dir / "_overview.png").exists()
    assert (out_dir / "_trail.png").exists()
    assert (out_dir / "_report.json").exists()


def test_end_to_end_rejects_flash_outliers_and_preserves_dtype(tmp_path):
    frames_dir = tmp_path / "in"
    out_dir = tmp_path / "out"
    truth = make_transit_frames(frames_dir, n_frames=14, wobble=0.8,
                                 flash_blob_at=(280.0, 200.0),
                                 dtype=np.uint16)
    report = run(frames_dir, out_dir, PipelineOptions(box_size=48, seed=5))
    for res in report.frames:
        tx, ty = truth[res.index]
        assert abs(res.position[0] - tx) <= TOLERANCE_PX
        assert abs(res.position[1] - ty) <= TOLERANCE_PX

    crop = load_frame(out_dir / "frame_005.tiff")
    assert crop.dtype == np.uint16
    assert crop.shape == (48, 48)
    # the spurious blob was detected ...
    flash = [d for d in report.detections
             if abs(d.x - 280.0) < 5 and abs(d.y - 200.0) < 5]
    assert flash
    # ... but rejected by the straight-line constraint
    rejected = [ok for d, ok in zip(report.detections, report.inlier_mask)
                if abs(d.x - 280.0) < 5 and abs(d.y - 200.0) < 5]
    assert not any(rejected)

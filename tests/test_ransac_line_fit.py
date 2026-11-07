"""Tests for RANSAC linear-motion fitting."""

from __future__ import annotations

import numpy as np
import pytest

from sattransit.line_fit import LineFitError, fit_motion, residual_rms
from tests.synthetic import make_detection


def _line_detections(n=20, start=(10.0, 5.0), velocity=(2.0, -1.0)):
    return [make_detection(i, start[0] + velocity[0] * i, start[1] + velocity[1] * i)
            for i in range(n)]


def test_fit_motion_recovers_noiseless_line():
    dets = _line_detections()
    model, inliers = fit_motion(dets, tolerance=0.5, min_inliers=10, rng=0)
    assert model.vx == pytest.approx(2.0)
    assert model.vy == pytest.approx(-1.0)
    assert model.x0 == pytest.approx(10.0)
    assert model.y0 == pytest.approx(5.0)
    assert int(inliers.sum()) == len(dets)
    assert residual_rms(model, dets, inliers) == pytest.approx(0.0, abs=1e-9)


def test_fit_motion_rejects_outliers():
    dets = _line_detections()
    outliers = [make_detection(100 + k, 150.0 + 30.0 * k, 90.0 - 20.0 * k)
                for k in range(6)]
    all_dets = dets + outliers
    order = np.random.default_rng(1).permutation(len(all_dets))
    shuffled = [all_dets[i] for i in order]
    model, inliers = fit_motion(shuffled, tolerance=1.0, min_inliers=10, rng=2)
    assert int(inliers.sum()) == len(dets)
    assert model.vx == pytest.approx(2.0, abs=1e-6)
    # every original line detection is an inlier, every outlier is rejected
    for k, source_index in enumerate(order):
        assert bool(inliers[k]) == (source_index < len(dets))


def test_fit_motion_requires_enough_inliers():
    dets = [make_detection(i, 100.0 + 37.0 * i, 200.0 - 11.0 * i) for i in range(3)]
    with pytest.raises(LineFitError):
        fit_motion(dets, tolerance=1.0, min_inliers=10, rng=3)

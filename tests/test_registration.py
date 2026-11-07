"""Tests for phase-correlation registration conventions."""

from __future__ import annotations

import numpy as np

from sattransit.registration import phase_correlate, warp_to_reference
from tests.synthetic import make_background


def test_phase_correlate_recovers_integer_shift():
    ref = make_background(120, 160, seed=5)
    sy, sx = -4, 7  # np.roll axis order (rows, cols)
    rolled = np.roll(ref, shift=(sy, sx), axis=(0, 1))
    (dx, dy), confidence = phase_correlate(ref, rolled)
    assert abs(dx - sx) < 0.2 and abs(dy - sy) < 0.2
    assert confidence > 0.2


def test_warp_to_reference_inverts_shift():
    ref = make_background(120, 160, seed=6)
    sy, sx = 3, -5  # np.roll axis order (rows, cols)
    rolled = np.roll(ref, shift=(sy, sx), axis=(0, 1))
    (dx, dy), _ = phase_correlate(ref, rolled)
    # estimate accurate to a fraction of a pixel ...
    assert abs(dx - sx) < 0.25 and abs(dy - sy) < 0.25
    # ... so un-warping reproduces the reference away from the wrapped borders;
    # residual sub-pixel error from the Hann window keeps this from being
    # bit-exact (a sign error in the warp would leave a ~10 px displacement)
    warped = warp_to_reference(rolled, (dx, dy))
    assert np.abs(warped[15:-15, 15:-15] - ref[15:-15, 15:-15]).max() < 0.05

# sattransit

Open-source post-processing helper for **satellite transits in front of the Sun or
the Moon**. Given a folder of TIFF frames capturing a transit, sattransit:

1. **detects the satellite in every frame** (dark silhouette *or* sunlit satellite,
   over solar or lunar detail — small Starlink-class satellites included),
2. **validates the detections** by requiring them to lie on a straight,
   constant-velocity trajectory (orbital motion) across the frame sequence, and
3. **writes same-size TIFF crops** (default 128x128) with the satellite centred,
   ready for lucky-imaging style stacking and sharpening.

It is intended as a modern, maintained replacement for the PIPP object-detection
step of this workflow.

## How it works

| Stage | Module | Notes |
|---|---|---|
| Frame discovery | `image_io.py` | natural (chronological) filename sort |
| Wobble compensation | `sattransit/registration.py` | sub-pixel phase correlation vs. a satellite-suppressed reference; handles seeing/tracking jitter of the locked background |
| Background model | `background.py` | per-pixel temporal median — the satellite is at any pixel only briefly, so it vanishes from the background |
| Candidate detection | `detection.py` | difference imaging + connected components; polarity-agnostic (works for dark *and* bright satellites) |
| Trajectory validation | `line_fit.py` | RANSAC fit of `p(t) = p0 + v*t` rejects limb artifacts, cosmic rays, hot pixels |
| Cropping | `pipeline.py` | positions mapped back to the original frames, crops padded if the satellite is near an edge |

Diagnostics: `_overview.png` (all candidates, inliers, fitted line), `_trail.png`
(maximum difference projection showing the satellite track) and `_report.json`
(full machine-readable results) are written next to the crops.

## Installation

Python 3.10+ required.

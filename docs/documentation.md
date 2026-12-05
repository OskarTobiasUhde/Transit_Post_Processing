# sattransit — GUI Documentation

*GUI-assisted post-processing of satellite transits in front of the Sun or the Moon.*

sattransit replaces the object-detection step of the PIPP-based lucky-imaging
workflow: it takes the frames of a transit, helps you mark where the satellite
is in every frame, and writes satellite-centred, same-size TIFF crops (default
**128x128 px**) ready for stacking and sharpening.

---

## Table of contents

1. [Overview](#1-overview)
2. [Installation](#2-installation)
3. [Launching the GUI](#3-launching-the-gui)
4. [The window at a glance](#4-the-window-at-a-glance)
5. [Workflow walkthrough](#5-workflow-walkthrough)
   - 5.1 Set the home folder
   - 5.2 Add input images
   - 5.3 The frame list (left)
   - 5.4 Viewing frames (centre): zoom, scroll, pan
   - 5.5 Navigating between frames
   - 5.6 Drawing the satellite bounding boxes
   - 5.7 Processing
6. [What processing does internally](#6-what-processing-does-internally)
7. [Output files](#7-output-files)
8. [Architecture](#8-architecture)
9. [Module reference](#9-module-reference)
10. [Configuration](#10-configuration)
11. [Troubleshooting & failure modes](#11-troubleshooting--failure-modes)
12. [Development](#12-development)

---

## 1. Overview

A transit session typically looks like this:

- You capture **~50 frames** of the Sun or Moon while a satellite crosses it.
  The satellite appears at a **different position in every frame** (orbital
  motion: it travels along a straight line), while the background disc stays
  locked in place apart from a little seeing-induced wobble.
- Small satellites (e.g. Starlink, ~60 m) are hard to detect automatically:
  fully automatic detectors confuse them with solar/lunar surface detail.
- **sattransit's approach:** *you* draw a rough bounding box around the
  satellite in each frame — a few seconds of work per frame that raises the
  result quality enormously. The tool then pinpoints the satellite *inside
  your box* with difference imaging, verifies the detections against the
  expected straight-line motion, and cuts out centred 128x128 crops.

The user-drawn boxes are **only a search hint**: the exact satellite centre in
the output crops is found automatically, so the boxes do not need to be tight
or pixel-perfect.

## 2. Installation

Python **3.10+** is required.

```bash
# from the repository root
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt -e .[dev]
```

Dependencies (see `requirements.txt`):

| Package         | Purpose                                        |
|-----------------|------------------------------------------------|
| numpy           | array processing                               |
| opencv-python   | morphology, connected components, phase correlation |
| tifffile        | TIFF input/output                              |
| PyQt5           | the GUI                                        |

## 3. Launching the GUI

```bash
python -m sattransit          # from the repository root
# or, when installed as a package:
sattransit-gui
```

The old command-line interface was removed; there is no CLI any more.

## 4. The window at a glance

```
┌──────────────────────────────────────────────────────────────────┐
│ File  ▾            (Set Home Folder… / Add Images… / Quit)       │
├──────────────┬───────────────────────────────────────────────────┤
│ Frames       │                                                   │
│ (time order) │                                                   │
│ ┌──────────┐ │                                                   │
│ │frame_000 │ │              current frame image                  │
│ │frame_001◄│ │        (zoom / scroll / pan / draw box)           │
│ │frame_002 │ │                                                   │
│ │  ...     │ │                                                   │
│ └──────────┘ │                                                   │
│  scrollable  │                                                   │
├──────────────┴───────────────────────────────────────────────────┤
│               [◀]  [▶]                              [Process]    │
│   status bar: home, frame x/y, boxes drawn n/m                   │
└──────────────────────────────────────────────────────────────────┘
```

- **Menu bar (top):** *File → Set Home Folder…* and *File → Add Images…*
  open the operating system's native file-management dialogs.
- **Left:** the frame list — one row per image, file name only, scrollable.
  The row of the currently displayed frame is highlighted.
- **Centre:** the current frame.
- **Bottom middle:** the ◀ / ▶ navigation buttons; **bottom right:** the
  *Process* button.
- **Status bar (bottom):** chosen home folder, frame counter, and how many
  boxes have been drawn.

## 5. Workflow walkthrough

### 5.1 Set the home folder

*File → Set Home Folder…* opens the OS folder browser. The home folder is
where processing results are written: `<home folder>/output/`.

### 5.2 Add input images

*File → Add Images…* opens a native multi-file selection dialog (filter
`TIFF images (*.tif *.tiff)`). Select any number of frames; they are appended
to the list (duplicates are ignored). The **list order is the time order**
used for processing, and it equals the order in which you picked the files.

### 5.3 The frame list (left)

- **Scroll** through the file names.
- **Right-click** a row → *Remove from list* to drop that frame from the
  active selection (its drawn box is discarded with it).
- **Drag rows** up/down to change the frame order (e.g. if your file naming
  does not sort chronologically).
- Drawn bounding boxes are bound to the *file*, not the row position —
  reordering or removing other frames never mixes up your boxes.

### 5.4 Viewing frames (centre): zoom, scroll, pan

| Input                          | Action                                        |
|--------------------------------|-----------------------------------------------|
| `Ctrl` + mouse wheel           | zoom in / out, anchored at the mouse cursor   |
| `+` / `-` (also `=`)           | zoom in / out, anchored at the view centre    |
| mouse wheel                    | scroll **up/down** in the magnified image     |
| `Shift` + mouse wheel          | scroll **left/right** in the magnified image  |
| hold **middle** mouse button + drag | pan the visible section of the frame     |

### 5.5 Navigating between frames

- Click the **◀ / ▶** buttons at the bottom centre, or
- press the **Left / Right arrow keys**.

The currently displayed frame is highlighted in the left list. **Every frame
change resets the magnification** so the full frame is visible again.

### 5.6 Drawing the satellite bounding boxes

With a frame displayed (fully or magnified), **press and hold the left mouse
button** and drag a rectangle around the satellite, then release. The box:

- is stored per frame — switching to another frame and back restores it
  (drawn as a red overlay),
- works at any zoom level (coordinates are tracked in original image pixels),
- replaces the previous box when you redraw on the same frame,
- does not need to be tight — just make sure the satellite is fully inside
  and the box is not much larger than necessary.

Cycle through all frames (→) and draw one box each. The status bar shows
`Boxes drawn n/m`; the **Process button stays disabled until every frame has
a box**.

### 5.7 Processing

Press **Process** (bottom right) once all boxes are drawn. The pipeline runs
in a background thread (the window stays responsive; the button shows
*Processing…*). When it finishes you get a summary dialog: how many crops were
written to `<home folder>/output`, how many were pinpointed automatically vs.
falling back to the box centre, plus any warnings.

## 6. What processing does internally

1. **Wobble compensation** (`registration.py`) — the background disc jitters
   by a few pixels between frames (seeing/tracking). Sub-pixel phase
   correlation against a satellite-suppressed reference estimates each
   frame's translation. Individual correlations can fail when the satellite
   dominates the frame; such outliers are detected and repaired by
   interpolation between trustworthy neighbouring frames.
2. **Satellite-free background** (`background.py`) — the temporal median of
   the aligned frames: the satellite occupies any pixel only briefly, so it
   vanishes from the median image.
3. **ROI-constrained detection** (`detection.detect_in_roi`) — your bounding
   box is mapped into the aligned frame and the frame-vs-background difference
   image is analysed **only inside the box**: pixels above a noise-sigma
   threshold are grouped into blobs (connected components); the strongest blob
   is the satellite candidate. Background features *outside* your box can
   never produce candidates — this is the whole point of the guided approach.
   The threshold uses the *global* frame-difference noise sigma, so the
   solar/lunar limb inside a box cannot hide a faint satellite.
4. **Sub-pixel refinement** (`refinement.refine_positions`) — on the
   difference image, the strongest *connected* signal cluster inside your box
   is located and an intensity-weighted centroid pins the satellite to
   sub-pixel accuracy. This is more precise than the thresholded blob
   centroid and immune to other signal patches sharing the box.
5. **Trajectory consolidation** (`refinement.consolidate_position`) — the
   satellite must move along a straight line at constant velocity. A RANSAC
   fit of `p(t) = p0 + v·t` through the satellite-derived positions
   (fitted in original frame coordinates, so registration errors cannot bias
   it) validates the positions and repairs broken ones: a frame whose
   position flew grossly off the line — or where no signal was found — is
   re-placed by *content arbitration* between the model prediction and the
   sharpest feature on the line inside your box, then snapped with a local
   centroid. Mild off-line deviations (wobble-level) keep their measured
   position and are reported as warnings.
6. **Cropping** (`image_io.crop_box_subpixel`) — the final position is cut
   from the **original** frame (native bit depth) with **sub-pixel accuracy**:
   the fractional part of the position is applied via bilinear interpolation,
   so the satellite lands exactly on the crop centre (`(size-1)/2, (size-1)/2`)
   instead of being rounded to the nearest pixel.

Per-frame position sources (see `_report.json`): `detection` (blob centroid,
confirmed by refinement), `refined` (sub-pixel centroid located the
satellite), `model` (consolidated onto the fitted trajectory), `roi-centre`
(no signal found anywhere; box centre used).

If no significant object is found inside a box (e.g. a barely visible
satellite), the **box centre** is used as the satellite position and the fact
is reported — the output is still complete.

## 7. Output files

Written to `<home folder>/output/`:

| File                          | Content                                          |
|-------------------------------|--------------------------------------------------|
| `<frame stem>.tiff`           | 128x128 crop, satellite centred, native dtype    |
| `_report.json`                | machine-readable full report: per-frame positions, sources, ROI, shifts, warnings, options |
| `_overview.png`               | background with all detections (green = on the fitted line, grey = outlier) and the fitted trajectory |
| `_trail.png`                  | maximum difference projection showing the satellite track |

## 8. Architecture

```
sattransit/
├── gui/                     presentation layer (PyQt5)
│   ├── app.py               MainWindow: menus, layout, state, processing flow
│   ├── image_view.py        ImageView: zoom/pan/scroll + ROI rubber band
│   ├── frame_list.py        FrameListWidget: scroll, drag-reorder, remove
│   └── worker.py            ProcessWorker(QThread): runs the pipeline off the UI thread
├── guided.py                guided pipeline: ROIs → detection → refinement → crops
├── refinement.py            sub-pixel position refinement + trajectory consolidation
├── image_io.py              TIFF load/save, grayscale, z-normalisation, crop_box
├── registration.py          phase-correlation wobble compensation
├── background.py            temporal-median background model
├── detection.py             difference-imaging blob detection (+ detect_in_roi)
├── line_fit.py              RANSAC straight-line (constant-velocity) validation
├── diagnostics.py           _overview.png / _trail.png / _report.json
├── types.py                 Detection, MotionModel, Roi, GuidedReport …
└── util.py                  numeric helpers, percentile stretch, JSON serialisation
```

Design rules:

- **GUI ↔ processing separation:** `sattransit.gui` only collects user input
  (frame list + ROIs) and calls `run_guided()`; `run_guided()` has no Qt
  dependency and is fully testable headless.
- **ROIs are keyed by file path** inside the GUI, so removing/reordering rows
  never corrupts the box ↔ frame mapping; they are converted to
  frame-index-keyed only at processing time.
- The old CLI pipeline (`pipeline.py`, `cli.py`, `__main__` CLI dispatch) was
  **removed**; `python -m sattransit` now launches the GUI.

Data flow:

```
MainWindow ── frames: list[Path], rois: dict[int, Roi] ──► ProcessWorker (QThread)
                                                                │
                                                                ▼
   run_guided(frames, rois, <home>/output, GuidedOptions)
   ├── estimate_shifts()          wobble compensation (+ outlier repair)
   ├── build_background()         satellite-free median background
   ├── detect_in_roi() × N        ROI-constrained blob detection (coarse seed)
   ├── refine_positions() × N     sub-pixel centroid inside each ROI
   ├── fit_motion() (RANSAC)      trajectory fit in original frame coordinates
   ├── consolidate_position()     re-place failed/off-line frames (content arbitration)
   └── crop_box_subpixel()/save_crop()  128x128 TIFF crops + diagnostics + report
                                                                │
        QMessageBox summary ◄──── GuidedReport ────────────────┘
```

## 9. Module reference

### `sattransit.gui.app`
- `MainWindow` — window layout, menu actions, frame navigation, ROI storage,
  process orchestration. Key slots: `_add_images`, `_set_home_folder`,
  `_display_frame`, `_on_roi_drawn`, `_process`.
- `main()` — entry point (QApplication + MainWindow + event loop).

### `sattransit.gui.image_view`
- `ImageView(QGraphicsView)` — displays one frame; emits
  `roi_drawn(x, y, w, h)` in image pixels; implements the Ctrl/Shift/wheel,
  middle-drag-pan and left-draw interactions; `reset_zoom()` fits the full
  image (called on every frame change); `set_roi()` redraws a stored box;
  `zoom_in()`/`zoom_out()` are the targets of the window-wide `+`/`-`
  shortcuts registered by `MainWindow`.

### `sattransit.gui.frame_list`
- `FrameListWidget(QListWidget)` — `InternalMove` drag-reordering, right-click
  *Remove from list*, duplicate-free `add_frames()`, `frames()` returns paths
  in visual order.

### `sattransit.gui.worker`
- `ProcessWorker(QThread)` — wraps `run_guided()`; signals `finished_ok(report)`
  and `failed(message)`.

### `sattransit.guided`
- `GuidedOptions` — `box_size=128`, `snr_threshold=4.0`, `min_area=4`,
  `max_area_fraction=0.5`, `opening_size=3`, `line_tolerance=3.0`,
  `registration=True`, `padding_mode="reflect"`, `refine=True` (sub-pixel
  position refinement), `subpixel=True` (sub-pixel crop cutting),
  `diagnostics=True`, `seed=None`.
- `run_guided(frames, rois, output_dir, options) -> GuidedReport` — the whole
  processing stage; raises `GuidedError` for missing ROIs/frames.

### `sattransit.types`
- `Roi` — user bounding box (`x, y, w, h` in original pixels; `.center`,
  `.contains()`, `.shifted()`).
- `Detection`, `MotionModel`, `GuidedFrameResult`, `GuidedReport`.

### `sattransit.detection`
- `BlobDetector` — the difference-imaging engine: threshold → binary opening
  → connected components → SNR-ranked `Detection` list for any (sub)window.
- `detect_in_roi(frame_z, background_z, roi, frame_index, …)` — guided-mode
  wrapper around `BlobDetector`: runs it on the ROI window and returns only
  the strongest blob with coordinates back in full-frame pixels, or `None`.
  Accepts a global noise `sigma` override so the limb inside an ROI cannot
  inflate the threshold.

### `sattransit.refinement`
- `refine_positions(...)` — sub-pixel refinement: strongest connected signal
  cluster inside the ROI, intensity-weighted centroid.
- `consolidate_position(...)` — content-arbitrated trajectory consolidation
  for frames with failed/no measurement (model prediction vs. sharpest
  on-line feature inside the ROI, local-centroid snap).

## 10. Configuration

All processing knobs live in `GuidedOptions` (defaults are sensible; the GUI
uses the defaults). To expose more of them in the UI, add widgets to
`MainWindow._build_bottom_bar` and pass a customised `GuidedOptions` in
`MainWindow._process`.

Output crop size defaults to **128x128** (`GuidedOptions.box_size`); output
location is fixed to `<home folder>/output/`.

## 11. Troubleshooting & failure modes

| Symptom | Cause / handling |
|---|---|
| *Process* disabled | a home folder must be set, ≥1 frame selected, and **every** frame needs a box (see status bar counter). |
| "no significant object found inside the ROI" warning | detection found nothing above the noise threshold in the box; the position falls back to the box centre (and may then be consolidated onto the trajectory). Redraw a tighter box or check the frame. |
| "consolidated to the fitted trajectory" warning | the measured position in the listed frame(s) flew grossly off the linear orbital motion (usually a background feature inside the box fooled the centroid) — the position was re-placed onto the trajectory using the frame's content. Verify in the output. |
| "position slightly off the fitted trajectory" warning | wobble-level deviation, kept as measured. Harmless for stacking; redraw the box if it bothers you. |
| Crop looks off-centre | the satellite sits at the strongest signal cluster's centroid; for elongated/faint satellites redraw the box closer around it. |
| Crop has mirrored/odd borders | satellite near the frame edge; crops pad with `reflect` by default. |
| Duplicate stem warning | two selected files share a basename (e.g. from different folders); crops would overwrite each other — rename inputs. |
| Processing freeze | none: processing runs in a `ProcessWorker` thread; errors surface in a message box. |
| `Could not load the Qt platform plugin "xcb" in ".../cv2/qt/plugins"` / `QObject::moveToThread` on startup | `import cv2` exports `QT_QPA_PLATFORM_PLUGIN_PATH` into OpenCV's bundled Qt plugins, which PyQt5 cannot use. Fixed automatically: `sattransit/gui/__init__.py` removes cv2-owned plugin paths before any `QApplication` is created. If you hit it in a custom embedding, unset `QT_QPA_PLATFORM_PLUGIN_PATH` (and `QT_PLUGIN_PATH`) before creating the `QApplication`. |
| GUI does not start on a headless server | Qt needs a display; use `QT_QPA_PLATFORM=offscreen` (no interaction) or an X server / VNC. |
| Unreadable TIFF | the frame is reported and skipped; fix or remove the file and re-run. |

## 12. Development

```bash
pip install -r requirements.txt -e .[dev]
.venv/bin/python -m pytest tests/ -q
```

Test layout:

- `tests/synthetic.py` — renders synthetic transit TIFF sequences (moving
  satellite blob, wobble, spurious blobs, 8/16-bit).
- `tests/test_guided_pipeline.py` — end-to-end: ROIs around the true
  positions → crops centred within tolerance; ROI-constraining check;
  ROI-centre fallback; error cases.
- `tests/test_gui_smoke.py` — offscreen (`QT_QPA_PLATFORM=offscreen`) GUI
  tests: window boot, add/navigate, ROI storage, removal semantics,
  zoom-reset-on-frame-change, worker thread, full GUI-state → `run_guided`
  flow.
- `tests/test_ransac_line_fit.py`, `tests/test_registration.py`,
  `tests/test_image_io.py` — unit tests for the CV core (unchanged).

Headless run of the app:

```bash
QT_QPA_PLATFORM=offscreen python -m sattransit
```

## Appendix A — Requirements coverage

| Requirement (GUI redesign) | Where implemented |
|---|---|
| Menu line at top with home-folder + input-image selection via native OS dialogs | `gui/app.py` `_build_menu_bar` (`QFileDialog` wrappers) |
| Left column: filename rows, scrollable, right-click remove, drag to reorder | `gui/frame_list.py` `FrameListWidget` |
| Centre image display | `gui/image_view.py` `ImageView` |
| Zoom via `Ctrl`+wheel or `+`/`-` | `ImageView.wheelEvent`; window shortcuts in `app.py` `_build_shortcuts` → `ImageView.zoom_in()/zoom_out()` |
| Wheel scrolls up/down, `Shift`+wheel scrolls left/right | `ImageView.wheelEvent` |
| Pan by holding the mouse (middle) button | `ImageView.mousePress/Move/ReleaseEvent` (`MiddleButton`) |
| Bottom-centre ◀ / ▶ buttons + Left/Right arrow keys; current frame highlighted in the list | `app.py` `_build_bottom_bar`, `_build_shortcuts`, `_display_frame` |
| Frame change resets magnification | `app.py` `_display_frame` → `ImageView.reset_zoom()` |
| Left-drag bounding box, remembered per frame | `ImageView` rubber band → `app.py` `_on_roi_drawn` / `rois_by_path`; restored via `ImageView.set_roi` |
| Bottom-right *Process* button once all frames have boxes | `app.py` `_process` / `_update_status` |
| Detection constrained to the boxes; same "similar" object across frames | `guided.py` (`detect_in_roi` + `refinement.refine_positions` + `line_fit.fit_motion` validation/consolidation) |
| 128x128 satellite-centred crops per input frame written to `./output/` | `guided.py` → `<home folder>/output/<stem>.tiff` (sub-pixel accurate via `crop_box_subpixel`) |

## Appendix B — Changes from the previous CLI version

The original requirement (a pure command-line tool) was superseded by the
GUI design. Removed as part of the redesign:

- `sattransit/cli.py` — the whole argparse CLI.
- `sattransit/pipeline.py` — the fully automatic (unguided) pipeline;
  replaced by `sattransit/guided.py`, which takes user-drawn ROIs.
- `detection.py`: the `Detector` protocol, `DETECTOR_REGISTRY`,
  `make_detector()` and the `LearningDetector` placeholder had only the old
  pipeline as consumer and are gone; `BlobDetector` remains the engine and
  gained the guided `detect_in_roi()` wrapper.
- `[project.scripts]` entry `sattransit` → `sattransit-gui`;
  `python -m sattransit` now launches the GUI instead of the CLI.

Kept unchanged: the CV core (`image_io`, `registration`, `background`,
`detection.BlobDetector`, `line_fit`, `diagnostics`, `util`, `types`) and its
unit tests. Added since: `refinement.py` (sub-pixel refinement + trajectory
consolidation) and `image_io.crop_box_subpixel` (sub-pixel crop cutting).


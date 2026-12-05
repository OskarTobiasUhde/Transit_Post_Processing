# sattransit

GUI-assisted post-processing helper for **satellite transits in front of the
Sun or the Moon**. You draw a rough bounding box around the satellite in each
frame; sattransit pinpoints it automatically inside that box (difference
imaging against a satellite-free background model, straight-line trajectory
validation) and writes same-size TIFF crops (default **128x128**) centred on
the satellite — ready for lucky-imaging style stacking and sharpening.

It is intended as a modern, maintained replacement for the PIPP
object-detection step of this workflow. The user-drawn boxes prevent solar/
lunar background features from being mistaken for the satellite, which makes
even small Starlink-class satellites work reliably.

## Quick start

```bash
pip install -r requirements.txt -e .
python -m sattransit          # or: sattransit-gui
```

1. *File → Set Home Folder…* — results are written to `<home>/output/`.
2. *File → Add Images…* — select the transit frames (TIFF).
3. Draw a bounding box around the satellite in every frame (left mouse drag),
   navigate with the ◀ / ▶ buttons or the arrow keys; zoom with `Ctrl`+wheel
   or `+`/`-`, scroll with the wheel, pan with the middle mouse button.
4. Press **Process**.

## Documentation

See **[docs/documentation.md](docs/documentation.md)** for the full manual,
architecture, module reference and troubleshooting.

## Tests

```bash
pip install -e .[dev]
python -m pytest tests/ -q
```

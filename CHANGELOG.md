# Changelog

All notable changes to **Wardrobe Vision Engine** are documented here.
This project follows [Semantic Versioning](https://semver.org).

---

## [2.0.0] — 2026-04-22

### Breaking

- **Package rename:** `tgi` → `wardrobe_vision_engine` (install: `pip install -e .`, import: `from wardrobe_vision_engine...`).
- **PyPI distribution name:** `wardrobe-vision-engine` (replaces `tgi`).
- **CLI:** `wardrobe-vision-gui`, `wardrobe-vision-detect`, `wardrobe-vision-train` (replaces `tgi-*`).
- **Environment variables:** prefer `WVE_DATASETS_ROOT` and `WVE_RUNS_ROOT`; `TGI_*` still accepted as legacy aliases.
- **Layout:** single source of truth under `src/wardrobe_vision_engine/`; dataset YAML files live in `configs/datasets/`.
- **Removed** duplicate root-level `detect_*.py`, `train_*.py`, `convert_*.py`, and `gui_launcher.py`; use console scripts or `python -m wardrobe_vision_engine...`.

### Branding

- Project name: **Wardrobe Vision Engine**. Removed **TENSI** from primary docs, LICENSE, GUI titles, and conda env name (`wardrobe-vision-engine`).

### Added

- `src/wardrobe_vision_engine/cli.py` — entry points for detect/train CLIs.
- `docs/` tree with quickstart, run instructions, setup guides; historical notes under `docs/archive/`.

### Fixed

- GUI launcher runs modules via `python -m wardrobe_vision_engine...` (no longer requires duplicate scripts at repo root).

---

## [1.0.0] — prior releases

Pre-open-source and `tgi` layout. See git history for details.

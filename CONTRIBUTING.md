# Contributing to Wardrobe Vision Engine

Thank you for your interest in contributing. Below is how to get started.

## Code of Conduct

This project follows the [Contributor Covenant v2.1](CODE_OF_CONDUCT.md). By participating you agree to abide by its terms.

## How to contribute

### Reporting bugs

1. Search [existing issues](https://github.com/hmazin/Wardrobe_Vision_Engine/issues) first.
2. Open a new issue with a clear title, steps to reproduce, expected vs actual behaviour, environment (Python, OS, GPU, key package versions), and a traceback if applicable.

### Pull requests

1. Fork the repository and create a branch: `git checkout -b feat/my-feature`
2. **Dev environment:**
   ```bash
   conda create -n wve-dev python=3.10 -y
   conda activate wve-dev
   pip install -e ".[dev]"
   pre-commit install
   ```
3. Run `pytest`, `ruff check src tests`, `black --check src tests`.
4. Open a PR against `master`.

## Coding standards

- Python **3.10+**; use `pathlib` for paths.
- Line length **100** (Black + Ruff).
- New webcam detection scripts should subclass `wardrobe_vision_engine.core.detector.BaseDetector` when they fit the shared loop pattern.
- Paths must come from `wardrobe_vision_engine.core.config` or environment variables — no hardcoded home directories in committed code.
- New behaviour should have tests under `tests/` when practical.

## Adding a detection script

1. Add `src/wardrobe_vision_engine/detect/my_feature.py` with a `main()` entry.
2. Register the module in:
   - `wardrobe_vision_engine/cli.py` (`_DETECT_SCRIPTS`) for the `wardrobe-vision-detect` CLI
   - `wardrobe_vision_engine/gui/launcher.py` (`SCRIPT_MODULE_MAP`) for the GUI
3. Run `pytest` and install with `pip install -e .` to verify `python -m wardrobe_vision_engine.detect.my_feature`.

## Adding a training script

1. Add `src/wardrobe_vision_engine/train/...` using paths from `wardrobe_vision_engine.core.config`.
2. Register in `wardrobe_vision_engine/cli.py` (`_TRAIN_SCRIPTS`).

## Model weights

- Do not commit `*.pt` / large binaries; they are gitignored.
- Use [Hugging Face Hub](https://huggingface.co) or your own hosting; see `scripts/upload_weights_to_hf.py`.
- Update the README if you publish official weights.

## Dataset licences

| Dataset        | Notes                          |
|----------------|--------------------------------|
| DeepFashion2   | Non-commercial research use    |
| ModaNet        | CC BY 4.0 (attribute)          |
| COCO (YOLO)    | CC BY 4.0                      |

Do not add dataset files to pull requests.

## Questions

Open a [GitHub issue](https://github.com/hmazin/Wardrobe_Vision_Engine/issues) or [Discussion](https://github.com/hmazin/Wardrobe_Vision_Engine/discussions).

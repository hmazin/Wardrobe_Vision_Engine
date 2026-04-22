"""
Central path configuration for Wardrobe Vision Engine.

Override paths with environment variables:

  WVE_DATASETS_ROOT  – directory that holds all datasets   (default: ~/datasets)
  WVE_RUNS_ROOT      – directory for Ultralytics run output (default: ~/runs)

Legacy aliases (deprecated, still honored if WVE_* unset):
  TGI_DATASETS_ROOT, TGI_RUNS_ROOT
"""
import os
from pathlib import Path

# ---------------------------------------------------------------------------
# Roots
# ---------------------------------------------------------------------------
# This file: src/wardrobe_vision_engine/core/config.py → project root = 4 levels up
PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent.parent.parent


def _env_path(primary: str, legacy: str, default: str) -> Path:
    val = os.environ.get(primary) or os.environ.get(legacy)
    if val:
        return Path(val).expanduser()
    return Path(os.path.expanduser(default))


DATASETS_ROOT: Path = _env_path("WVE_DATASETS_ROOT", "TGI_DATASETS_ROOT", "~/datasets")
RUNS_ROOT: Path = _env_path("WVE_RUNS_ROOT", "TGI_RUNS_ROOT", "~/runs")

# ---------------------------------------------------------------------------
# DeepFashion2 paths
# ---------------------------------------------------------------------------

DEEPFASHION2_KAGGLE_ROOT: Path = DATASETS_ROOT / "DeepFashion2_kaggle" / "DeepFashion2"
DEEPFASHION2_YOLO_ROOT: Path = DATASETS_ROOT / "deepfashion2_yolo"
DEEPFASHION2_YOLO_FULL_ROOT: Path = DATASETS_ROOT / "deepfashion2_yolo_full"

# ---------------------------------------------------------------------------
# ModaNet paths
# ---------------------------------------------------------------------------

MODANET_COCO_ROOT: Path = DATASETS_ROOT / "modanet_coco"
MODANET_YOLO_ROOT: Path = DATASETS_ROOT / "modanet_yolo"
MODANET_YOLO3_ROOT: Path = DATASETS_ROOT / "modanet_yolo3"
MODANET_SEG_ROOT: Path = DATASETS_ROOT / "modanet_yolo_segmentation"
MODANET_SEG2_ROOT: Path = DATASETS_ROOT / "modanet_yolo_segmentation2"

# ---------------------------------------------------------------------------
# Dataset YAML files (under configs/datasets/ at project root)
# ---------------------------------------------------------------------------

_DATASET_DIR = PROJECT_ROOT / "configs" / "datasets"

DEEPFASHION2_YAML: Path = _DATASET_DIR / "deepfashion2_garments.yaml"
DEEPFASHION2_FULL_YAML: Path = _DATASET_DIR / "deepfashion2_full.yaml"
MODANET_YAML: Path = _DATASET_DIR / "modanet.yaml"
MODANET_SEG_YAML: Path = _DATASET_DIR / "modanet_segmentation.yaml"

# ---------------------------------------------------------------------------
# Training run output directories
# ---------------------------------------------------------------------------

DETECT_RUNS_DIR: Path = RUNS_ROOT / "detect"
SEGMENT_RUNS_DIR: Path = RUNS_ROOT / "segment"

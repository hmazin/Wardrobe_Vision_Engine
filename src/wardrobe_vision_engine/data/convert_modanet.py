from ultralytics.data.converter import convert_coco
from pathlib import Path
from wardrobe_vision_engine.core.config import MODANET_COCO_ROOT, MODANET_YOLO_ROOT

DATA_ROOT = MODANET_COCO_ROOT

# Use the CLEANED annotations
ANNOTATIONS_DIR = DATA_ROOT / "annotations_clean"

SAVE_DIR = MODANET_YOLO_ROOT
SAVE_DIR.mkdir(parents=True, exist_ok=True)

convert_coco(
    labels_dir=str(ANNOTATIONS_DIR),
    save_dir=str(SAVE_DIR),
    use_segments=False,    # detection only
    use_keypoints=False,   # no keypoints
    cls91to80=False,       # IMPORTANT: don't remap classes (ModaNet ≠ COCO 91 classes)
    # lvis=False           # leave default unless you know it's LVIS
)

print("Conversion done. Check:", SAVE_DIR)

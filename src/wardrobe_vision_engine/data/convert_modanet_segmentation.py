"""
Convert ModaNet COCO format annotations to YOLO format with segmentation enabled.
This script converts ModaNet dataset for YOLO segmentation training.
"""
from ultralytics.data.converter import convert_coco
from pathlib import Path
from wardrobe_vision_engine.core.config import MODANET_COCO_ROOT, MODANET_SEG_ROOT

DATA_ROOT = MODANET_COCO_ROOT

# Use the CLEANED annotations
ANNOTATIONS_DIR = DATA_ROOT / "annotations_clean"

# Output directory for segmentation dataset
SAVE_DIR = MODANET_SEG_ROOT
SAVE_DIR.mkdir(parents=True, exist_ok=True)

print("Converting ModaNet COCO annotations to YOLO segmentation format...")
print(f"Source annotations: {ANNOTATIONS_DIR}")
print(f"Output directory: {SAVE_DIR}")

convert_coco(
    labels_dir=str(ANNOTATIONS_DIR),
    save_dir=str(SAVE_DIR),
    use_segments=True,     # Enable segmentation (polygon masks)
    use_keypoints=False,   # No keypoints
    cls91to80=False,       # IMPORTANT: don't remap classes (ModaNet ≠ COCO 91 classes)
)

print(f"\n✓ Conversion complete!")
print(f"✓ Segmentation dataset saved to: {SAVE_DIR}")
print(f"\nNext steps:")
print(f"1. Verify the dataset structure in: {SAVE_DIR}")
print(f"2. Check that segmentation masks are present in: {SAVE_DIR}/labels/")
print(f"3. Run training with: python train_modanet_segmentation.py")





"""
Link ModaNet images to YOLO segmentation dataset directory.
This creates symbolic links from the original images to the YOLO dataset structure.
"""
from pathlib import Path
from wardrobe_vision_engine.core.config import MODANET_COCO_ROOT, MODANET_SEG2_ROOT

# Where the original images really are
IMG_SRC = MODANET_COCO_ROOT / "images"

# Where YOLO expects train images
IMG_DST_TRAIN = MODANET_SEG2_ROOT / "images" / "train"
IMG_DST_VAL = MODANET_SEG2_ROOT / "images" / "val"

# Where YOLO labels for train/val are
LABEL_TRAIN = MODANET_SEG2_ROOT / "labels" / "modanet2018_train"
LABEL_VAL = MODANET_SEG2_ROOT / "labels" / "modanet2018_val"

IMG_DST_TRAIN.mkdir(parents=True, exist_ok=True)
IMG_DST_VAL.mkdir(parents=True, exist_ok=True)

def link_images(label_dir, img_dst_dir, split_name):
    missing = 0
    linked = 0
    
    for label_path in label_dir.glob("*.txt"):
        stem = label_path.stem  # e.g. "0000003"
        src_img = IMG_SRC / f"{stem}.jpg"
        
        if not src_img.exists():
            print(f"Missing image for {stem} in {split_name}")
            missing += 1
            continue
        
        dst_img = img_dst_dir / src_img.name
        if not dst_img.exists():
            dst_img.symlink_to(src_img)
            linked += 1
    
    print(f"{split_name}: Linked {linked} images, missing {missing}.")
    return linked, missing

# Link train images
train_linked, train_missing = link_images(LABEL_TRAIN, IMG_DST_TRAIN, "Train")

# Link val images
val_linked, val_missing = link_images(LABEL_VAL, IMG_DST_VAL, "Val")

print(f"\nTotal: Linked {train_linked + val_linked} images, missing {train_missing + val_missing}.")





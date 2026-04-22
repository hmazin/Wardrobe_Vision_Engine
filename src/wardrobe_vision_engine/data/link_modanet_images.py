from pathlib import Path
from wardrobe_vision_engine.core.config import MODANET_COCO_ROOT, MODANET_YOLO3_ROOT

# Where the original images really are
IMG_SRC = MODANET_COCO_ROOT / "images"

# Where YOLO expects train images
IMG_DST_TRAIN = MODANET_YOLO3_ROOT / "images" / "modanet2018_train"

# Where YOLO labels for train are
LABEL_TRAIN = MODANET_YOLO3_ROOT / "labels" / "modanet2018_train"

IMG_DST_TRAIN.mkdir(parents=True, exist_ok=True)

missing = 0
linked = 0

for label_path in LABEL_TRAIN.glob("*.txt"):
    stem = label_path.stem  # e.g. "0000003"
    src_img = IMG_SRC / f"{stem}.jpg"

    if not src_img.exists():
        print("Missing image for", stem)
        missing += 1
        continue

    dst_img = IMG_DST_TRAIN / src_img.name
    if not dst_img.exists():
        dst_img.symlink_to(src_img)
        linked += 1

print(f"Linked {linked} images, missing {missing}.")

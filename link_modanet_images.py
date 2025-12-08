from pathlib import Path

# Where the original images really are
IMG_SRC = Path("/home/tensi/datasets/modanet_coco/images")

# Where YOLO expects train images
IMG_DST_TRAIN = Path("/home/tensi/datasets/modanet_yolo3/images/modanet2018_train")

# Where YOLO labels for train are
LABEL_TRAIN = Path("/home/tensi/datasets/modanet_yolo3/labels/modanet2018_train")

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

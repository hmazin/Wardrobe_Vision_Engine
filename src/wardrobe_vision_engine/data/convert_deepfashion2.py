import os
import json
import shutil
from pathlib import Path

import cv2

from wardrobe_vision_engine.core.config import DEEPFASHION2_KAGGLE_ROOT, DEEPFASHION2_YOLO_ROOT

# ----------------------------------------------------------------------
# CONFIG – ROOT WHERE KAGGLE DEEPFASHION2 IS
# ----------------------------------------------------------------------

DEEPFASHION2_ROOT = DEEPFASHION2_KAGGLE_ROOT

# Output YOLO dataset root
OUTPUT_ROOT = DEEPFASHION2_YOLO_ROOT

# Optional: subsample for quick tests; set to None to use all images.
MAX_TRAIN_IMAGES = None       # e.g. 50000
MAX_VAL_IMAGES = None         # e.g. 5000

# Category mapping: DeepFashion2 category_id -> YOLO class id
# 1: short sleeve top
# 2: long sleeve top
# 3: short sleeve outwear
# 4: long sleeve outwear
# 5: vest
# 6: sling
# 7: shorts
# 8: trousers
# 9: skirt
# 10: short sleeve dress
# 11: long sleeve dress
# 12: vest dress
# 13: sling dress
CATEGORY_MAP = {
    1: 0,  # top
    2: 0,  # top
    5: 0,  # top
    6: 0,  # top

    3: 1,  # outerwear
    4: 1,  # outerwear

    7: 2,  # shorts

    8: 3,  # trousers

    9: 4,  # skirt

    10: 5,  # dress
    11: 5,  # dress
    12: 5,  # dress
    13: 5,  # dress
}


def find_split_dirs(root: Path, split: str):
    """
    Try to find image & annotation directories for a given split ('train' or 'validation')
    under DEEPFASHION2_ROOT, even if naming varies slightly.
    We look for a folder named exactly `split` somewhere under root,
    then search inside it for `image`/`images` and `annos`/`annotations`.
    """
    split_dirs = list(root.rglob(split))
    if not split_dirs:
        raise FileNotFoundError(f"Could not find any directory named '{split}' under {root}")

    for split_root in split_dirs:
        if not split_root.is_dir():
            continue

        img_dir = None
        ann_dir = None

        # Try common image dir names
        for name in ["image", "images", "img"]:
            candidate = split_root / name
            if candidate.is_dir():
                img_dir = candidate
                break

        # Try common annotation dir names
        for name in ["annos", "annotations", "anno"]:
            candidate = split_root / name
            if candidate.is_dir():
                ann_dir = candidate
                break

        if img_dir is not None and ann_dir is not None:
            print(f"[{split}] Using images from: {img_dir}")
            print(f"[{split}] Using annos  from: {ann_dir}")
            return img_dir, ann_dir

    raise FileNotFoundError(
        f"Found split '{split}' directories under {root}, "
        f"but none contained both 'image(s)' and 'annos/annotations' subfolders."
    )


def ensure_dirs(split: str):
    """
    Create YOLO-style dirs for a split (train or val).
    """
    images_out = OUTPUT_ROOT / "images" / split
    labels_out = OUTPUT_ROOT / "labels" / split
    images_out.mkdir(parents=True, exist_ok=True)
    labels_out.mkdir(parents=True, exist_ok=True)
    return images_out, labels_out


def process_split(split: str, max_images: int | None):
    """
    Convert one split (train or validation) to YOLO format.
    """
    print(f"\nProcessing split: {split}")

    images_in, annos_in = find_split_dirs(DEEPFASHION2_ROOT, split)
    images_out, labels_out = ensure_dirs("train" if split == "train" else "val")

    json_files = sorted(f for f in annos_in.iterdir() if f.suffix == ".json")
    if max_images is not None:
        json_files = json_files[:max_images]

    total = len(json_files)
    print(f"Found {total} annotation files for split '{split}'")

    for idx, json_path in enumerate(json_files, start=1):
        if idx % 1000 == 0 or idx == total:
            print(f"  [{split}] {idx}/{total} files processed")

        stem = json_path.stem   # e.g. "000001"
        img_path = images_in / f"{stem}.jpg"
        if not img_path.exists():
            # Some images may be .png
            png_path = images_in / f"{stem}.png"
            if png_path.exists():
                img_path = png_path
            else:
                continue

        # Read image to get width/height
        img = cv2.imread(str(img_path))
        if img is None:
            continue
        h, w = img.shape[:2]

        with open(json_path, "r") as f:
            anno = json.load(f)

        yolo_lines = []

        # Items are stored as additional keys; skip image-level keys
        for key, item in anno.items():
            if key in ("source", "pair_id"):
                continue
            if not isinstance(item, dict):
                continue
            if "bounding_box" not in item or "category_id" not in item:
                continue

            cat_id = int(item["category_id"])
            if cat_id not in CATEGORY_MAP:
                continue

            yolo_cls = CATEGORY_MAP[cat_id]
            x1, y1, x2, y2 = item["bounding_box"]  # [x1,y1,x2,y2]

            # Clamp to image boundaries
            x1 = max(0, min(int(x1), w - 1))
            x2 = max(0, min(int(x2), w - 1))
            y1 = max(0, min(int(y1), h - 1))
            y2 = max(0, min(int(y2), h - 1))
            if x2 <= x1 or y2 <= y1:
                continue

            bw = x2 - x1
            bh = y2 - y1
            cx = x1 + bw / 2.0
            cy = y1 + bh / 2.0

            cx_norm = cx / w
            cy_norm = cy / h
            bw_norm = bw / w
            bh_norm = bh / h

            yolo_lines.append(
                f"{yolo_cls} {cx_norm:.6f} {cy_norm:.6f} {bw_norm:.6f} {bh_norm:.6f}"
            )

        if not yolo_lines:
            continue

        out_img_path = images_out / img_path.name
        if not out_img_path.exists():
            shutil.copy2(img_path, out_img_path)

        label_path = labels_out / f"{stem}.txt"
        with open(label_path, "w") as f:
            f.write("\n".join(yolo_lines))

    print(f"Done split: {split}")


def main():
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)

    process_split("train", MAX_TRAIN_IMAGES)
    process_split("validation", MAX_VAL_IMAGES)


if __name__ == "__main__":
    main()

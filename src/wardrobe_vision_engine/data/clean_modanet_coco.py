import json
from pathlib import Path
from wardrobe_vision_engine.core.config import MODANET_COCO_ROOT

SRC_DIR = MODANET_COCO_ROOT / "annotations"
DST_DIR = MODANET_COCO_ROOT / "annotations_clean"
DST_DIR.mkdir(parents=True, exist_ok=True)

for json_path in SRC_DIR.glob("*.json"):
    with open(json_path, "r") as f:
        data = json.load(f)

    cleaned_anns = []
    dropped = 0

    for ann in data.get("annotations", []):
        bbox = ann.get("bbox")

        # Drop if bbox is missing, wrong length, or has None
        if not bbox or len(bbox) != 4:
            dropped += 1
            continue
        if any(v is None for v in bbox):
            dropped += 1
            continue

        # Optional: drop clearly invalid boxes (zero or negative size)
        if bbox[2] <= 0 or bbox[3] <= 0:
            dropped += 1
            continue

        cleaned_anns.append(ann)

    print(f"{json_path.name}: kept {len(cleaned_anns)}, dropped {dropped}")
    data["annotations"] = cleaned_anns

    out_path = DST_DIR / json_path.name
    with open(out_path, "w") as f:
        json.dump(data, f)

print("Done. Cleaned JSONs written to", DST_DIR)

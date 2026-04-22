"""Console entry points for `wardrobe-vision-detect` and `wardrobe-vision-train`."""
import importlib
import sys

_DETECT_SCRIPTS = {
    "basic": "wardrobe_vision_engine.detect.basic",
    "object": "wardrobe_vision_engine.detect.object_detect",
    "object_colors": "wardrobe_vision_engine.detect.object_colors",
    "garment": "wardrobe_vision_engine.detect.garment",
    "custom": "wardrobe_vision_engine.detect.custom",
    "segmentation_colors": "wardrobe_vision_engine.detect.segmentation_colors",
    "qr_datamatrix": "wardrobe_vision_engine.detect.qr_datamatrix",
    "sam_interactive": "wardrobe_vision_engine.detect.sam_interactive",
    "sam_hybrid": "wardrobe_vision_engine.detect.yolo_sam_hybrid",
    "sam_stack": "wardrobe_vision_engine.detect.sam_stack_live",
    "fastsam": "wardrobe_vision_engine.detect.fastsam_live",
    "sam3_text": "wardrobe_vision_engine.detect.sam3_text",
    "sam3_video": "wardrobe_vision_engine.detect.sam3_video",
    "fashion_mnist": "wardrobe_vision_engine.detect.fashion_mnist",
}

_TRAIN_SCRIPTS = {
    "deepfashion2": "wardrobe_vision_engine.train.deepfashion2",
    "deepfashion2_v2": "wardrobe_vision_engine.train.deepfashion2_v2",
    "modanet_segmentation": "wardrobe_vision_engine.train.modanet_segmentation",
    "evaluate_modanet": "wardrobe_vision_engine.train.evaluate_modanet",
    "per_class_metrics": "wardrobe_vision_engine.train.get_per_class_metrics",
}


def main_detect() -> None:
    if len(sys.argv) < 2 or sys.argv[1] not in _DETECT_SCRIPTS:
        print("Usage: wardrobe-vision-detect <script_name>")
        print("Available:", ", ".join(sorted(_DETECT_SCRIPTS)))
        sys.exit(1)
    mod = importlib.import_module(_DETECT_SCRIPTS[sys.argv[1]])
    mod.main()


def main_train() -> None:
    if len(sys.argv) < 2 or sys.argv[1] not in _TRAIN_SCRIPTS:
        print("Usage: wardrobe-vision-train <script_name>")
        print("Available:", ", ".join(sorted(_TRAIN_SCRIPTS)))
        sys.exit(1)
    mod = importlib.import_module(_TRAIN_SCRIPTS[sys.argv[1]])
    mod.main()

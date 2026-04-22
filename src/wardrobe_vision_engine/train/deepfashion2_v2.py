"""
Train YOLOv8 on the full 13-class DeepFashion2 dataset.

This script uses all 13 original DeepFashion2 categories instead of the
6-class grouping used by train_deepfashion2.py.  Run convert_deepfashion2_to_yolo.py
first (with CATEGORY_MAP pointing to the full classes) to prepare the dataset.

Environment variables:
  WVE_DATASETS_ROOT – override the default ~/datasets base directory
  WVE_RUNS_ROOT     – override the default ~/runs   base directory
"""
from ultralytics import YOLO
from pathlib import Path
from wardrobe_vision_engine.core.config import DEEPFASHION2_FULL_YAML, DETECT_RUNS_DIR


def main():
    data_yaml   = str(DEEPFASHION2_FULL_YAML)
    project_dir = str(DETECT_RUNS_DIR)
    run_name    = "deepfashion2_full"

    if not Path(data_yaml).exists():
        print(f"Error: dataset YAML not found at: {data_yaml}")
        print("Please run convert_deepfashion2_to_yolo.py first to prepare the dataset,")
        print("then ensure deepfashion2_full.yaml points to the correct output directory.")
        return

    print(f"Loading base model: yolov8s.pt")
    model = YOLO("yolov8s.pt")

    print(f"Training on full DeepFashion2 dataset (13 classes)...")
    print(f"Dataset config : {data_yaml}")
    print(f"Output directory: {project_dir}/{run_name}")

    model.train(
        data=data_yaml,
        imgsz=640,
        epochs=30,
        batch=16,
        workers=8,
        amp=True,
        cache=False,
        project=project_dir,
        name=run_name,
        device=0,
        patience=10,
        save=True,
        save_period=5,
        val=True,
        plots=True,
        verbose=True,
    )

    best = Path(project_dir) / run_name / "weights" / "best.pt"
    print(f"\nTraining finished. Best weights: {best}")


if __name__ == "__main__":
    main()

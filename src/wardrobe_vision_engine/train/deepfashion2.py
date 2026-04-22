# train_deepfashion2.py
from ultralytics import YOLO
from pathlib import Path
from wardrobe_vision_engine.core.config import DEEPFASHION2_YAML, DETECT_RUNS_DIR


def main():
    data_yaml = str(DEEPFASHION2_YAML)
    project_dir = str(DETECT_RUNS_DIR)
    run_name = "deepfashion2_garments_dev_py"

    # Base model (same as CLI: model=yolov8n.pt or yolov8s.pt)
    model = YOLO("yolov8n.pt")  # or "yolov8s.pt" if you prefer the small model

    # Optional: force GPU 0
    # model.to("cuda:0")

    # Start training
    model.train(
        data=data_yaml,
        imgsz=512,
        epochs=15,
        batch=16,
        workers=8,
        amp=True,        # mixed precision
        cache=False,     # we saw caching is not helpful with your full dataset
        project=project_dir,
        name=run_name,
        device=0,        # use GPU:0 (set to "cpu" if needed)
    )

    print(f"Training finished. Check runs in: {project_dir}/{run_name}")


if __name__ == "__main__":
    main()

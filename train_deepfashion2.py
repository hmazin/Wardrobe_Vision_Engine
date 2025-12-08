# train_deepfashion2.py
from ultralytics import YOLO
from pathlib import Path


def main():
    # Paths (adapt if needed)
    data_yaml = "/home/tensi/datasets/deepfashion2_yolo/deepfashion2_garments.yaml"
    project_dir = "/home/tensi/runs/detect"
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

    # After training, best weights will be in:
    # /home/tensi/runs/detect/deepfashion2_garments_dev_py/weights/best.pt
    print(f"Training finished. Check runs in: {project_dir}/{run_name}")


if __name__ == "__main__":
    main()

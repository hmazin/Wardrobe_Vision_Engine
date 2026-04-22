"""
Train YOLO segmentation model on ModaNet dataset.
This script trains a YOLO segmentation model to detect and segment 13 fashion classes.
"""
from ultralytics import YOLO
from pathlib import Path
from wardrobe_vision_engine.core.config import MODANET_SEG_YAML, SEGMENT_RUNS_DIR


def main():
    data_yaml = str(MODANET_SEG_YAML)
    project_dir = str(SEGMENT_RUNS_DIR)
    run_name = "modanet_segmentation"
    
    # Base segmentation model (use segmentation model, not detection model)
    # Options: yolov8n-seg.pt, yolov8s-seg.pt, yolov8m-seg.pt, yolov8l-seg.pt, yolov8x-seg.pt
    # Or YOLO11: yolo11n-seg.pt, yolo11s-seg.pt, yolo11m-seg.pt, yolo11l-seg.pt, yolo11x-seg.pt
    base_model = "yolov8n-seg.pt"  # Start with nano for faster training, upgrade if needed
    
    print(f"Loading base model: {base_model}")
    model = YOLO(base_model)
    
    # Verify dataset YAML exists
    if not Path(data_yaml).exists():
        print(f"Error: Dataset YAML not found at: {data_yaml}")
        print("Please run convert_modanet_segmentation.py first to create the dataset.")
        return
    
    print(f"Training on ModaNet segmentation dataset...")
    print(f"Dataset config: {data_yaml}")
    print(f"Output directory: {project_dir}/{run_name}")
    
    # Start training
    model.train(
        data=data_yaml,
        imgsz=640,          # Image size (640 is standard, can increase to 1280 for better accuracy)
        epochs=100,         # Number of training epochs
        batch=16,           # Batch size (reduce if out of memory: 8, 4, or 2)
        workers=8,          # Number of data loading workers
        amp=True,           # Mixed precision training (faster, less memory)
        cache=False,        # Don't cache images (set to True if you have enough RAM)
        project=project_dir,
        name=run_name,
        device=0,           # GPU device (use "cpu" if no GPU, or [0,1] for multiple GPUs)
        patience=50,        # Early stopping patience (stop if no improvement for 50 epochs)
        save=True,          # Save checkpoints
        save_period=10,     # Save checkpoint every N epochs
        val=True,           # Validate during training
        plots=True,         # Generate training plots
        verbose=True,       # Verbose output
    )
    
    # After training, best weights will be in:
    # {project_dir}/{run_name}/weights/best.pt
    best_model_path = Path(project_dir) / run_name / "weights" / "best.pt"
    print(f"\n✓ Training finished!")
    print(f"✓ Best model saved to: {best_model_path}")
    print(f"✓ All results in: {project_dir}/{run_name}")
    print(f"\nTo use the trained model:")
    print(f"  model = YOLO('{best_model_path}')")
    print(f"  results = model('path/to/image.jpg')")


if __name__ == "__main__":
    main()





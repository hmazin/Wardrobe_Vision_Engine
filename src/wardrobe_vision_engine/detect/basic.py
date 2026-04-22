"""
Basic real-time YOLO detection on a webcam feed.

Environment variables:
  YOLO_MODEL_PATH  – path to .pt weights (default: yolov8x.pt)
  CAMERA_INDEX, VIDEO_WIDTH, VIDEO_HEIGHT, VIDEO_FPS
  RECORD_VIDEO, RECORD_VIDEO_PATH
"""
import os
import numpy as np
from ultralytics import YOLO
from wardrobe_vision_engine.core.detector import BaseDetector


class BasicDetector(BaseDetector):

    def load_model(self) -> None:
        model_path = os.environ.get("YOLO_MODEL_PATH", "yolov8x.pt")
        print(f"Loading model: {model_path}")
        self.model = YOLO(model_path)

    def process_frame(self, frame: np.ndarray) -> np.ndarray:
        results = self.model(frame, verbose=False)
        return results[0].plot()

    def window_title(self) -> str:
        return f"YOLOv8 — camera {self.camera_index}"


def main():
    BasicDetector().run()


if __name__ == "__main__":
    main()

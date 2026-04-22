"""
Real-time YOLO object detection with Lab-based color analysis.

Detects objects from COCO classes and labels each bounding box with its
dominant color. Supports optional text-based filtering (e.g. "red car").

Environment variables (set by the GUI launcher or manually):
  YOLO_MODEL_PATH   – path to .pt weights (default: yolov8x.pt)
  FILTER_TEXT       – e.g. "red bottle" (optional)
  FILTER_CLASS_NAME – filter by class name only (optional)
  CAMERA_INDEX      – camera device index (default: 0)
  VIDEO_WIDTH       – capture width  (default: 1280)
  VIDEO_HEIGHT      – capture height (default: 720)
  VIDEO_FPS         – capture FPS    (default: 30)
  RECORD_VIDEO      – "1" to enable recording
  RECORD_VIDEO_PATH – output file path (default: output.mp4)
  SHOW_COLOR        – "0" to hide color labels (default: 1)
"""
from ultralytics import YOLO
import cv2
import numpy as np
import signal
import sys
from wardrobe_vision_engine.core.filter_text_parser import parse_filter_text, matches_filter

CAMERA_INDEX = 0


# ---------------------------------------------------------------------------
# Color helpers (Lab color space)
# ---------------------------------------------------------------------------

def _lab_mean(pixels_bgr: np.ndarray):
    if pixels_bgr is None or pixels_bgr.size == 0:
        return None
    n = pixels_bgr.shape[0]
    if n > 10000:
        idx = np.random.choice(n, 10000, replace=False)
        pixels_bgr = pixels_bgr[idx]
    lab = cv2.cvtColor(pixels_bgr.reshape(-1, 1, 3).astype(np.uint8),
                       cv2.COLOR_BGR2LAB).reshape(-1, 3).astype(np.float32)
    return float(lab[:, 0].mean()), float(lab[:, 1].mean()), float(lab[:, 2].mean())


def _color_name(L: float, a: float, b: float) -> str:
    a_c, b_c = a - 128.0, b - 128.0
    chroma = np.sqrt(a_c ** 2 + b_c ** 2)
    if chroma < 12:
        return "white" if L > 200 else ("black" if L < 60 else "gray")
    hue = (np.degrees(np.arctan2(b_c, a_c))) % 360
    if hue < 30 or hue >= 330:   return "red"
    if hue < 60:                  return "orange"
    if hue < 120:                 return "yellow"
    if hue < 210:                 return "green"
    if hue < 270:                 return "blue"
    return "purple"


_COLOR_BGR = {
    "red": (0, 0, 255), "orange": (0, 165, 255), "yellow": (0, 255, 255),
    "green": (0, 255, 0), "blue": (255, 0, 0), "purple": (255, 0, 255),
    "black": (30, 30, 30), "white": (255, 255, 255), "gray": (128, 128, 128),
    "unknown": (200, 200, 200),
}


def get_color(frame: np.ndarray, x1, y1, x2, y2):
    h, w = frame.shape[:2]
    x1, x2 = max(0, x1), min(x2, w - 1)
    y1, y2 = max(0, y1), min(y2, h - 1)
    if x2 <= x1 or y2 <= y1:
        return "unknown", _COLOR_BGR["unknown"]
    crop = frame[y1:y2, x1:x2]
    hb, wb = crop.shape[:2]
    if hb < 5 or wb < 5:
        return "unknown", _COLOR_BGR["unknown"]
    m = 0.15
    center = crop[int(hb*m):int(hb*(1-m)), int(wb*m):int(wb*(1-m))]
    if center.size == 0:
        center = crop
    lab = _lab_mean(center.reshape(-1, 3))
    if lab is None:
        return "unknown", _COLOR_BGR["unknown"]
    name = _color_name(*lab)
    return name, _COLOR_BGR.get(name, _COLOR_BGR["unknown"])


def cleanup(cap, writer, path=None):
    if cap:
        cap.release()
    if writer:
        writer.release()
        if path:
            import os
            if os.path.exists(path) and os.path.getsize(path) > 0:
                print(f"\nRecording saved: {path} ({os.path.getsize(path)/(1024*1024):.2f} MB)")
    cv2.destroyAllWindows()


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    import os

    model_path = os.environ.get("YOLO_MODEL_PATH", "yolov8x.pt")
    print(f"Loading model: {model_path}")
    model = YOLO(model_path)

    filter_text = os.environ.get("FILTER_TEXT", "").strip()
    filter_class = os.environ.get("FILTER_CLASS_NAME", "").strip() or None
    filter_color = None
    if filter_text:
        filter_color, filter_class = parse_filter_text(filter_text)
        print(f"Filter: '{filter_text}' → color={filter_color}, class={filter_class}")

    camera_index = int(os.environ.get("CAMERA_INDEX", str(CAMERA_INDEX)))
    video_width  = int(os.environ.get("VIDEO_WIDTH",  "1280"))
    video_height = int(os.environ.get("VIDEO_HEIGHT", "720"))
    video_fps    = int(os.environ.get("VIDEO_FPS",    "30"))
    show_color   = os.environ.get("SHOW_COLOR", "1") == "1"

    cap = cv2.VideoCapture(camera_index)
    if not cap.isOpened():
        print(f"Error: cannot open camera {camera_index}")
        return
    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  video_width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, video_height)
    cap.set(cv2.CAP_PROP_FPS,          video_fps)
    print(f"Camera {camera_index}: {int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))}x"
          f"{int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))} @ {int(cap.get(cv2.CAP_PROP_FPS))}fps")

    record_video = os.environ.get("RECORD_VIDEO", "0") == "1"
    video_path   = os.environ.get("RECORD_VIDEO_PATH", "output.mp4")
    width, height, fps = video_width, video_height, video_fps
    writer = None
    if record_video:
        for codec_name, fourcc in [
            ("H264", cv2.VideoWriter_fourcc(*"H264")),
            ("avc1", cv2.VideoWriter_fourcc(*"avc1")),
            ("X264", cv2.VideoWriter_fourcc(*"X264")),
            ("mp4v", cv2.VideoWriter_fourcc(*"mp4v")),
            ("MJPG", cv2.VideoWriter_fourcc(*"MJPG")),
        ]:
            writer = cv2.VideoWriter(video_path, fourcc, fps, (width, height))
            if writer.isOpened():
                print(f"Recording → {video_path} ({codec_name}, {width}x{height} @ {fps}fps)")
                break
            writer.release()
            writer = None
        if writer is None:
            print("Warning: could not initialise video writer — recording disabled.")
            record_video = False

    def _signal(sig, frame):
        cleanup(cap, writer, video_path)
        sys.exit(0)

    signal.signal(signal.SIGINT,  _signal)
    signal.signal(signal.SIGTERM, _signal)

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                print("Error: failed to read frame.")
                break

            results = model(frame, verbose=False)
            result  = results[0]
            out     = frame.copy()

            if result.boxes is not None:
                h_f, w_f = frame.shape[:2]
                for box in result.boxes:
                    x1, y1, x2, y2 = [int(v) for v in box.xyxy[0].cpu().numpy()]
                    x1 = max(0, min(x1, w_f-1)); x2 = max(0, min(x2, w_f-1))
                    y1 = max(0, min(y1, h_f-1)); y2 = max(0, min(y2, h_f-1))
                    if x2 <= x1 or y2 <= y1:
                        continue

                    cls_id     = int(box.cls[0])
                    conf       = float(box.conf[0])
                    class_name = model.names.get(cls_id, str(cls_id))
                    color_name, bgr = get_color(frame, x1, y1, x2, y2)

                    if not matches_filter(color_name, class_name, filter_color, filter_class):
                        continue

                    label = f"{class_name} ({color_name}) {conf:.2f}" if show_color \
                            else f"{class_name} {conf:.2f}"

                    brightness = 0.299*bgr[2] + 0.587*bgr[1] + 0.114*bgr[0]
                    text_color = (0, 0, 0) if brightness > 128 else (255, 255, 255)

                    cv2.rectangle(out, (x1, y1), (x2, y2), bgr, 2)
                    (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
                    ty = max(th + 6, y1)
                    cv2.rectangle(out, (x1, ty-th-6), (x1+tw+4, ty), bgr, -1)
                    cv2.putText(out, label, (x1+2, ty-4),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.6, text_color, 2, cv2.LINE_AA)

            if writer is not None and writer.isOpened():
                if out.shape[:2] != (height, width):
                    out = cv2.resize(out, (width, height))
                writer.write(out)

            title = "Object Detection with Colors"
            if record_video:
                title += " [RECORDING]"
            cv2.putText(out, "Press 'q' to quit",
                        (10, out.shape[0]-10), cv2.FONT_HERSHEY_SIMPLEX,
                        0.7, (255, 255, 255), 2, cv2.LINE_AA)
            cv2.imshow(title, out)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    except KeyboardInterrupt:
        print("\nInterrupted.")
    except Exception as exc:
        print(f"\nError: {exc}")
    finally:
        cleanup(cap, writer, video_path)


if __name__ == "__main__":
    main()

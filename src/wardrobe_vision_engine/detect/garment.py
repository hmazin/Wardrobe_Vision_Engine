from ultralytics import YOLO
import cv2
import numpy as np
from wardrobe_vision_engine.core.filter_text_parser import parse_filter_text, matches_filter

# Camera index
CAMERA_INDEX = 0  # adjust if needed

def lab_color_from_pixels(pixels_bgr: np.ndarray):
    """
    Compute mean Lab (L*, a*, b*) from a set of BGR pixels.
    pixels_bgr: (N, 3) uint8 or similar.
    Returns (L, a, b) in OpenCV's Lab space (L 0–255, a/b 0–255).
    """
    if pixels_bgr is None or pixels_bgr.size == 0:
        return None

    # If too many pixels, subsample for speed
    N = pixels_bgr.shape[0]
    if N > 10000:
        idx = np.random.choice(N, 10000, replace=False)
        pixels_bgr = pixels_bgr[idx]

    # Convert to Lab
    pixels_bgr = pixels_bgr.reshape(-1, 1, 3).astype(np.uint8)
    pixels_lab = cv2.cvtColor(pixels_bgr, cv2.COLOR_BGR2LAB).reshape(-1, 3)

    L = pixels_lab[:, 0].astype(np.float32)
    a = pixels_lab[:, 1].astype(np.float32)
    b = pixels_lab[:, 2].astype(np.float32)

    # Mean Lab
    L_mean = float(L.mean())
    a_mean = float(a.mean())
    b_mean = float(b.mean())

    return L_mean, a_mean, b_mean


def color_name_from_lab(L: float, a: float, b: float) -> str:
    """
    Map mean Lab values to a coarse color name.
    OpenCV Lab: L in [0,255], a/b in [0,255], with 128 ≈ neutral.
    """
    # Convert a,b to signed around neutral (128)
    a_c = a - 128.0
    b_c = b - 128.0

    # Chroma (distance from gray axis)
    chroma = np.sqrt(a_c * a_c + b_c * b_c)

    # Grayscale handling: white / gray / black
    if chroma < 12:
        if L > 200:
            return "white"
        elif L < 60:
            return "black"
        else:
            return "gray"

    # Colored region: use hue angle in a*b* plane.
    # Angle in degrees: 0 = +a (red), 90 = +b (yellow), 180 = -a (green), 270 = -b (blue)
    hue_rad = np.arctan2(b_c, a_c)  # atan2(b, a)
    hue_deg = (hue_rad * 180.0 / np.pi) % 360.0

    # Adjusted ranges to improve yellow vs green
    if (hue_deg >= 330) or (hue_deg < 30):
        return "red"
    elif 30 <= hue_deg < 60:
        return "orange"
    elif 60 <= hue_deg < 120:
        return "yellow"
    elif 120 <= hue_deg < 210:
        return "green"
    elif 210 <= hue_deg < 270:
        return "blue"
    elif 270 <= hue_deg < 330:
        return "purple"
    else:
        return "unknown"


def color_name_to_bgr(color_name: str):
    """
    Map a color name to a BGR tuple for drawing.
    """
    mapping = {
        "red": (0, 0, 255),
        "orange": (0, 165, 255),
        "yellow": (0, 255, 255),
        "green": (0, 255, 0),
        "blue": (255, 0, 0),
        "purple": (255, 0, 255),
        "pink": (203, 192, 255),
        "black": (0, 0, 0),
        "white": (255, 255, 255),
        "gray": (128, 128, 128),
        "unknown": (255, 255, 255),
    }
    return mapping.get(color_name, (255, 255, 255))


def get_label_colors(bgr_color: tuple[int, int, int]):
    """
    Given a BGR background color, choose a contrasting text color.
    - Background: object color (bgr_color)
    - Text: white if background is dark, black if background is bright
    """
    b, g, r = bgr_color

    # Approximate luminance / brightness
    brightness = 0.299 * r + 0.587 * g + 0.114 * b

    if brightness < 128:
        text_color = (255, 255, 255)  # white text on dark background
    else:
        text_color = (0, 0, 0)        # black text on light background

    bg_color = bgr_color
    return text_color, bg_color


def get_color_name_from_box(frame: np.ndarray, x1: int, y1: int, x2: int, y2: int):
    """
    Estimate color from the *central region* of the bounding box (no segmentation).
    """
    h_frame, w_frame = frame.shape[:2]

    # Clamp to frame
    x1 = max(0, min(x1, w_frame - 1))
    x2 = max(0, min(x2, w_frame - 1))
    y1 = max(0, min(y1, h_frame - 1))
    y2 = max(0, min(y2, h_frame - 1))

    if x2 <= x1 or y2 <= y1:
        return "unknown", (255, 255, 255)

    # Crop box
    crop = frame[y1:y2, x1:x2]
    h_box, w_box = crop.shape[:2]
    if h_box < 5 or w_box < 5:
        return "unknown", (255, 255, 255)

    # Use only central region to reduce background influence
    margin = 0.15  # 15% margin on each side
    cx1 = int(w_box * margin)
    cx2 = int(w_box * (1.0 - margin))
    cy1 = int(h_box * margin)
    cy2 = int(h_box * (1.0 - margin))

    center_crop = crop[cy1:cy2, cx1:cx2]
    if center_crop.size == 0:
        center_crop = crop

    # Flatten pixels
    object_pixels = center_crop.reshape(-1, 3)

    lab_mean = lab_color_from_pixels(object_pixels)
    if lab_mean is None:
        return "unknown", (255, 255, 255)

    L_mean, a_mean, b_mean = lab_mean
    color_name = color_name_from_lab(L_mean, a_mean, b_mean)
    bgr_color = color_name_to_bgr(color_name)

    return color_name, bgr_color


def cleanup_resources(cap, video_writer, video_path=None):
    """Clean up camera and video writer resources."""
    if cap is not None:
        cap.release()
    if video_writer is not None:
        video_writer.release()
        # Ensure video is properly finalized
        if video_path:
            import os
            if os.path.exists(video_path):
                file_size = os.path.getsize(video_path)
                if file_size > 0:
                    print(f"\nRecording saved to: {video_path} ({file_size / (1024*1024):.2f} MB)")
                else:
                    print(f"\nWarning: Recording file is empty: {video_path}")
                    try:
                        os.remove(video_path)
                    except:
                        pass
            else:
                print(f"\nWarning: Recording file was not created: {video_path}")
    cv2.destroyAllWindows()


def main():
    # Detection model (no segmentation)
    # Check for environment variable first (set by GUI launcher), otherwise use default
    import os
    import signal
    import sys
    
    MODEL_PATH = os.environ.get("YOLO_MODEL_PATH", "")
    if not MODEL_PATH:
        print("Warning: YOLO_MODEL_PATH not set. Please select a model in the GUI or set the environment variable.")
        print("  Example: export YOLO_MODEL_PATH=/path/to/your/best.pt")
        return
    print(f"Loading model from: {MODEL_PATH}")
    model = YOLO(MODEL_PATH)

    print("Model classes:", model.names)
    
    # Parse filter text if provided
    filter_text = os.environ.get("FILTER_TEXT", "").strip()
    filter_color = None
    filter_class = None
    if filter_text:
        filter_color, filter_class = parse_filter_text(filter_text)
        print(f"Filter text: '{filter_text}'")
        if filter_color:
            print(f"  - Color filter: {filter_color}")
        if filter_class:
            print(f"  - Class filter: {filter_class}")
        if not filter_color and not filter_class:
            print(f"  - Warning: Could not parse filter, showing all detections")

    # Get video quality settings from environment (with defaults)
    video_width = int(os.environ.get("VIDEO_WIDTH", "1280"))
    video_height = int(os.environ.get("VIDEO_HEIGHT", "720"))
    video_fps = int(os.environ.get("VIDEO_FPS", "30"))
    
    print(f"Video settings: {video_width}x{video_height} @ {video_fps} FPS")
    
    # Open camera
    cap = cv2.VideoCapture(CAMERA_INDEX, cv2.CAP_V4L2)
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, video_width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, video_height)
    cap.set(cv2.CAP_PROP_FPS, video_fps)

    if not cap.isOpened():
        print(f"Error: Could not open camera at index {CAMERA_INDEX}")
        return

    # Get actual camera resolution (may differ from requested)
    actual_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or video_width
    actual_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or video_height
    actual_fps = int(cap.get(cv2.CAP_PROP_FPS)) or video_fps
    
    print(f"Actual camera resolution: {actual_width}x{actual_height} @ {actual_fps} FPS")
    print(f"Using camera index {CAMERA_INDEX}. Press 'q' to quit.")
    
    # Check if recording is enabled
    record_video = os.environ.get("RECORD_VIDEO", "0") == "1"
    video_writer = None
    video_path = None
    # Use video quality settings for recording (not camera's actual resolution)
    width, height = video_width, video_height
    fps = video_fps
    if record_video:
        video_path = os.environ.get("RECORD_VIDEO_PATH", "output.mp4")
        # Try different codecs in order of Teams/MP4 compatibility
        codecs = [
            ('H264', cv2.VideoWriter_fourcc(*'H264')),  # Best for Teams (H.264)
            ('avc1', cv2.VideoWriter_fourcc(*'avc1')),  # Alternative H.264
            ('X264', cv2.VideoWriter_fourcc(*'X264')),  # x264 encoder
            ('mp4v', cv2.VideoWriter_fourcc(*'mp4v')),  # MPEG-4 Part 2
            ('MJPG', cv2.VideoWriter_fourcc(*'MJPG')),  # Motion JPEG fallback
        ]
        video_writer = None
        for codec_name, fourcc in codecs:
            video_writer = cv2.VideoWriter(video_path, fourcc, fps, (width, height))
            if video_writer.isOpened():
                print(f"Recording to: {video_path} (codec: {codec_name}, {width}x{height} @ {fps}fps)")
                break
            else:
                video_writer.release()
                video_writer = None
        if video_writer is None:
            print(f"Error: Could not initialize video writer. Recording disabled.")
            record_video = False
    
    # Set up signal handler for graceful shutdown
    def signal_handler(sig, frame):
        print("\n\nShutting down gracefully...")
        cleanup_resources(cap, video_writer, video_path)
        sys.exit(0)
    
    signal.signal(signal.SIGINT, signal_handler)
    signal.signal(signal.SIGTERM, signal_handler)

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                print("Error: Failed to read frame from camera.")
                break

            h_frame, w_frame = frame.shape[:2]

            # YOLO detection inference
            results = model(frame, verbose=False)
            result = results[0]

            annotated_frame = frame.copy()

            boxes = result.boxes

            if boxes is not None:
                for box in boxes:
                    # Box coordinates
                    x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                    x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)

                    # Clamp to frame size
                    x1 = max(0, min(x1, w_frame - 1))
                    x2 = max(0, min(x2, w_frame - 1))
                    y1 = max(0, min(y1, h_frame - 1))
                    y2 = max(0, min(y2, h_frame - 1))
                    if x2 <= x1 or y2 <= y1:
                        continue

                    # Class + confidence
                    cls_id = int(box.cls[0])
                    conf = float(box.conf[0])
                    class_name = model.names.get(cls_id, str(cls_id))

                    # Get color from the central part of the box
                    color_name, bgr_color = get_color_name_from_box(frame, x1, y1, x2, y2)

                    # Apply filter if specified
                    if not matches_filter(color_name, class_name, filter_color, filter_class):
                        continue  # Skip this detection if it doesn't match the filter

                    # Check if color should be shown
                    show_color = os.environ.get("SHOW_COLOR", "1") == "1"
                    
                    # Build label text
                    if show_color:
                        label = f"{class_name} ({color_name}) {conf:.2f}"
                    else:
                        label = f"{class_name} {conf:.2f}"

                    # Draw bounding box (object color)
                    cv2.rectangle(annotated_frame, (x1, y1), (x2, y2), bgr_color, 2)

                    # Text background and text
                    (tw, th), _ = cv2.getTextSize(
                        label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2
                    )
                    text_y = max(th + 6, y1)
                    bg_tl = (x1, text_y - th - 6)
                    bg_br = (x1 + tw + 4, text_y)

                    # Choose contrasting text & background based on object color
                    text_color, bg_color = get_label_colors(bgr_color)

                    # Background in object color
                    cv2.rectangle(annotated_frame, bg_tl, bg_br, bg_color, -1)

                    # Text in contrasting color
                    cv2.putText(
                        annotated_frame,
                        label,
                        (x1 + 2, text_y - 4),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.6,
                        text_color,
                        2,
                        cv2.LINE_AA,
                    )
            
            # Write frame to video if recording
            if video_writer is not None and video_writer.isOpened():
                # Ensure frame matches video dimensions
                if annotated_frame.shape[:2] != (height, width):
                    annotated_frame = cv2.resize(annotated_frame, (width, height))
                video_writer.write(annotated_frame)

            window_title = "Garment Detection with Colors"
            if record_video:
                window_title += " [RECORDING]"
            
            # Add quit instruction on frame
            cv2.putText(
                annotated_frame,
                "Press 'q' to quit",
                (10, annotated_frame.shape[0] - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (255, 255, 255),
                2,
                cv2.LINE_AA
            )
            
            cv2.imshow(window_title, annotated_frame)

            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    except KeyboardInterrupt:
        print("\n\nInterrupted by user...")
    except Exception as e:
        print(f"\n\nError occurred: {e}")
    finally:
        cleanup_resources(cap, video_writer, video_path)


if __name__ == "__main__":
    main()


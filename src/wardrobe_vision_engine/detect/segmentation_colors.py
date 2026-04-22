from ultralytics import YOLO
import cv2
import numpy as np
import signal
import sys
import os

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
    # You can tweak chroma and L thresholds to fit your camera.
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

    # >>> Adjusted ranges to improve yellow vs green <<<
    # Red: around +a
    if (hue_deg >= 330) or (hue_deg < 30):
        return "red"
    # Orange: between red and yellow
    elif 30 <= hue_deg < 60:
        return "orange"
    # Yellow: wide band around +b (center ≈ 90°)
    elif 60 <= hue_deg < 120:
        return "yellow"
    # Green: start further from yellow, around 120°+
    elif 120 <= hue_deg < 210:
        return "green"
    # Blue/cyan region
    elif 210 <= hue_deg < 270:
        return "blue"
    # Purple/magenta region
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


def get_color_name_from_mask(frame: np.ndarray, mask_small: np.ndarray) -> tuple[str, tuple[int, int, int]]:
    """
    frame: full BGR frame (H, W, 3)
    mask_small: mask from YOLO (Hm, Wm), float32 0–1
    Returns (color_name, bgr_color)
    """

    h_frame, w_frame = frame.shape[:2]

    # Resize mask to frame size
    mask_resized = cv2.resize(
        mask_small,
        (w_frame, h_frame),
        interpolation=cv2.INTER_NEAREST,
    )
    mask_bool = mask_resized > 0.5

    # Extract pixels under mask
    object_pixels = frame[mask_bool]  # (N_pixels, 3)

    lab_mean = lab_color_from_pixels(object_pixels)
    if lab_mean is None:
        return "unknown", (255, 255, 255)

    L_mean, a_mean, b_mean = lab_mean
    color_name = color_name_from_lab(L_mean, a_mean, b_mean)
    bgr_color = color_name_to_bgr(color_name)

    return color_name, bgr_color


def main():
    # Segmentation model
    # Check for environment variable first (set by GUI launcher), otherwise use default
    import os
    # Check for specific segmentation model selector, otherwise use YOLO_MODEL_PATH, otherwise default
    # Default to Seg_Models if available, otherwise use model name (Ultralytics will download if needed)
    default_model = "Seg_Models/yolo11x-seg.pt"
    if not os.path.exists(default_model):
        default_model = "yolo11x-seg.pt"  # Fallback to model name for Ultralytics download
    model_path = os.environ.get("SEG_MODEL_PATH", os.environ.get("YOLO_MODEL_PATH", default_model))
    print(f"Loading model from: {model_path}")
    model = YOLO(model_path)  # change to your seg weights if needed
    
    print("Model classes:", model.names)
    
    # Get target class filter from environment variable
    target_class_name = os.environ.get("FILTER_CLASS_NAME", "").strip()
    class_filter = None
    target_name_for_print = "ALL classes"
    
    if target_class_name and target_class_name != "":
        # Build name -> id mapping
        name_to_id = {name: idx for idx, name in model.names.items()}
        
        if target_class_name not in name_to_id:
            print(f"Error: class '{target_class_name}' not found in model.names")
            print("Available class names include (first 20 shown):")
            for i, (cid, cname) in enumerate(model.names.items()):
                if i >= 20:
                    print("...")
                    break
                print(f"  {cid}: {cname}")
            return
        
        target_class_id = name_to_id[target_class_name]
        class_filter = [target_class_id]
        target_name_for_print = f"ONLY '{target_class_name}' (id={target_class_id})"
        print(f"Filtering to show: {target_name_for_print}")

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
    # Use the video quality settings for recording (not camera's actual resolution)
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

            # YOLO segmentation inference with class filter
            results = model(
                frame,
                classes=class_filter,  # None -> all classes; [id] -> only that class
                verbose=False
            )
            result = results[0]

            annotated_frame = frame.copy()

            boxes = result.boxes
            masks = result.masks  # segmentation masks

            if boxes is not None and masks is not None:
                mask_data = masks.data.cpu().numpy()  # (N, Hm, Wm)

                for i, box in enumerate(boxes):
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

                    # Corresponding mask
                    if i >= mask_data.shape[0]:
                        continue

                    mask_small = mask_data[i]  # (Hm, Wm)

                    # Always detect the actual color for the label text
                    color_name, detected_bgr_color = get_color_name_from_mask(frame, mask_small)
                    
                    # Check if red mask is enabled (only affects visual mask, not text)
                    red_mask = os.environ.get("RED_MASK", "0") == "1"
                    
                    # Use red for visual mask if enabled, otherwise use detected color
                    if red_mask:
                        mask_bgr_color = (0, 0, 255)  # Red in BGR for mask visualization
                    else:
                        mask_bgr_color = detected_bgr_color

                    # Check if confidence and color should be shown
                    show_confidence = os.environ.get("SHOW_CONFIDENCE", "1") == "1"
                    show_color = os.environ.get("SHOW_COLOR", "1") == "1"
                    
                    # Build label text based on what should be shown (always use actual detected color)
                    label_parts = [class_name]
                    if show_color:
                        label_parts.append(f"({color_name})")
                    if show_confidence:
                        label_parts.append(f"{conf:.2f}")
                    
                    label = " ".join(label_parts)

                    # Get display mode from environment variable (default: "box")
                    display_mode = os.environ.get("SEG_DISPLAY_MODE", "box").lower()
                    
                    if display_mode == "mask":
                        # Draw segmentation mask only (no bounding box)
                        mask_resized = cv2.resize(
                            mask_small,
                            (w_frame, h_frame),
                            interpolation=cv2.INTER_NEAREST,
                        )
                        mask_bool = mask_resized > 0.5
                        
                        # Create colored mask overlay - only apply to mask regions
                        colored_mask = np.zeros_like(annotated_frame)
                        colored_mask[mask_bool] = mask_bgr_color  # Use mask_bgr_color (red if enabled)
                        
                        # Only blend where mask exists - preserve background elsewhere
                        mask_3channel = np.stack([mask_bool] * 3, axis=2).astype(np.float32)
                        annotated_frame = (
                            annotated_frame.astype(np.float32) * (1 - mask_3channel * 0.4) +
                            colored_mask.astype(np.float32) * (mask_3channel * 0.4)
                        ).astype(np.uint8)
                        
                        # Draw mask contour (use mask_bgr_color - red if enabled)
                        contours, _ = cv2.findContours(
                            mask_bool.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
                        )
                        cv2.drawContours(annotated_frame, contours, -1, mask_bgr_color, 2)
                    else:
                        # Draw bounding box only (default) - use detected color for box
                        cv2.rectangle(annotated_frame, (x1, y1), (x2, y2), detected_bgr_color, 2)

                    # Text background and text
                    (tw, th), _ = cv2.getTextSize(
                        label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2
                    )
                    text_y = max(th + 6, y1)
                    bg_tl = (x1, text_y - th - 6)
                    bg_br = (x1 + tw + 4, text_y)

                    # Choose contrasting text color (use detected color for text background)
                    text_color = (255, 255, 255) if sum(detected_bgr_color) < 400 else (0, 0, 0)
                    
                    cv2.rectangle(annotated_frame, bg_tl, bg_br, detected_bgr_color, -1)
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

            window_title = f"Segmentation Detection with Colors - {target_name_for_print}"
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
        print("\n\nShutting down gracefully...")
    except Exception as e:
        print(f"\n\nError occurred: {e}")
        import traceback
        traceback.print_exc()
    finally:
        cleanup_resources(cap, video_writer, video_path)


def cleanup_resources(cap, video_writer, video_path=None):
    """Clean up camera and video writer resources."""
    if cap is not None:
        cap.release()
    if video_writer is not None:
        video_writer.release()
        if video_path:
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
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()


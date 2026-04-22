"""
SAM Text-Interactive Segmentation
Enter text description (e.g., "red t-shirt", "blue dress") and SAM will segment only matching objects.
Combines YOLO detection, text filtering, and SAM segmentation.
"""

from ultralytics import YOLO
import cv2
import numpy as np
import os
import signal
import sys
from pathlib import Path
from wardrobe_vision_engine.core.filter_text_parser import parse_filter_text, matches_filter, COCO_CLASS_MAPPINGS, GARMENT_CLASS_MAPPINGS

# Try to import SAM
try:
    from segment_anything import sam_model_registry, SamPredictor
    SAM_AVAILABLE = True
except ImportError:
    SAM_AVAILABLE = False
    print("Warning: segment-anything not installed. Please install with: pip install segment-anything")

# Camera index
CAMERA_INDEX = 0  # adjust if needed

# Color identification functions
def lab_color_from_pixels(pixels_bgr: np.ndarray):
    """Compute mean Lab (L*, a*, b*) from a set of BGR pixels."""
    if pixels_bgr is None or pixels_bgr.size == 0:
        return None

    N = pixels_bgr.shape[0]
    if N > 10000:
        idx = np.random.choice(N, 10000, replace=False)
        pixels_bgr = pixels_bgr[idx]

    pixels_bgr = pixels_bgr.reshape(-1, 1, 3).astype(np.uint8)
    pixels_lab = cv2.cvtColor(pixels_bgr, cv2.COLOR_BGR2LAB).reshape(-1, 3)

    L = pixels_lab[:, 0].astype(np.float32)
    a = pixels_lab[:, 1].astype(np.float32)
    b = pixels_lab[:, 2].astype(np.float32)

    L_mean = float(L.mean())
    a_mean = float(a.mean())
    b_mean = float(b.mean())

    return L_mean, a_mean, b_mean


def color_name_from_lab(L: float, a: float, b: float) -> str:
    """Map mean Lab values to a coarse color name."""
    a_c = a - 128.0
    b_c = b - 128.0
    chroma = np.sqrt(a_c * a_c + b_c * b_c)

    if chroma < 12:
        if L > 200:
            return "white"
        elif L < 60:
            return "black"
        else:
            return "gray"

    hue_rad = np.arctan2(b_c, a_c)
    hue_deg = (hue_rad * 180.0 / np.pi) % 360.0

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
    """Map a color name to a BGR tuple for drawing."""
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


def get_color_name_from_mask(frame: np.ndarray, mask: np.ndarray):
    """Get color name from pixels within a mask."""
    h_frame, w_frame = frame.shape[:2]
    
    # Resize mask to frame size if needed
    if mask.shape != (h_frame, w_frame):
        mask = cv2.resize(mask.astype(np.uint8), (w_frame, h_frame), interpolation=cv2.INTER_NEAREST)
        mask = mask > 0.5
    
    # Get pixels within mask
    object_pixels = frame[mask]
    
    if object_pixels.size == 0:
        return "unknown", (255, 255, 255)
    
    lab_mean = lab_color_from_pixels(object_pixels)
    if lab_mean is None:
        return "unknown", (255, 255, 255)
    
    L_mean, a_mean, b_mean = lab_mean
    color_name = color_name_from_lab(L_mean, a_mean, b_mean)
    bgr_color = color_name_to_bgr(color_name)
    
    return color_name, bgr_color


def load_sam_model(model_type="vit_b", checkpoint_path=None):
    """Load SAM model."""
    if not SAM_AVAILABLE:
        raise ImportError("segment-anything is not installed")
    
    default_checkpoints = {
        "vit_h": "sam_vit_h_4b8939.pth",
        "vit_l": "sam_vit_l_0b3195.pth",
        "vit_b": "sam_vit_b_01ec64.pth"
    }
    
    if checkpoint_path is None:
        possible_paths = [
            Path.home() / ".cache" / "sam",
            Path.cwd() / "models",
            Path.cwd(),
        ]
        
        checkpoint_name = default_checkpoints.get(model_type, default_checkpoints["vit_b"])
        for base_path in possible_paths:
            test_path = base_path / checkpoint_name
            if test_path.exists():
                checkpoint_path = str(test_path)
                break
        
        if checkpoint_path is None:
            checkpoint_path = checkpoint_name
            print(f"Warning: SAM checkpoint not found. Please download {checkpoint_name}")
    
    sam = sam_model_registry[model_type](checkpoint=checkpoint_path)
    
    import torch
    device = "cuda" if torch.cuda.is_available() else "cpu"
    sam.to(device=device)
    
    predictor = SamPredictor(sam)
    print(f"Loaded SAM model: {model_type} on {device}")
    
    return predictor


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


def main():
    if not SAM_AVAILABLE:
        print("Error: segment-anything is not installed.")
        print("Please install with: pip install segment-anything")
        return
    
    print("\n" + "="*60)
    print("SAM Text-Interactive Segmentation")
    print("="*60)
    print("\nNote: SAM requires bounding boxes as input.")
    print("This script uses YOLO to detect objects, then filters by your text,")
    print("then uses SAM for precise segmentation of matching objects.")
    print("="*60 + "\n")
    
    # Load YOLO model (required to convert text to bounding boxes)
    yolo_model_path = os.environ.get("YOLO_MODEL_PATH", "yolov8x.pt")
    print(f"Loading YOLO model from: {yolo_model_path}")
    print("(YOLO is used to detect objects that match your text description)")
    yolo_model = YOLO(yolo_model_path)
    print("YOLO Model classes:", yolo_model.names)
    
    # Load SAM model
    sam_model_type = os.environ.get("SAM_MODEL_TYPE", "vit_b")
    sam_checkpoint = os.environ.get("SAM_CHECKPOINT_PATH", None)
    print(f"Loading SAM model: {sam_model_type}")
    try:
        sam_predictor = load_sam_model(sam_model_type, sam_checkpoint)
    except Exception as e:
        print(f"Error loading SAM model: {e}")
        return
    
    # Get filter text from environment or prompt user
    filter_text = os.environ.get("FILTER_TEXT", "").strip()
    
    # If no filter text provided, prompt user
    if not filter_text:
        print("\nEnter a text description to filter objects.")
        print("Examples:")
        print("  - 'red t-shirt' (for garment detection)")
        print("  - 'blue dress'")
        print("  - 'person' (for general object detection)")
        print("  - 'red' (any red object)")
        print("\nLeave empty to show all objects.")
        filter_text = input("\nEnter filter text (or press Enter for all): ").strip()
    
    # Determine which class mappings to use based on model
    # If using garment model, use garment mappings; otherwise COCO
    use_garment_mappings = False
    if "garment" in yolo_model_path.lower() or any(name in ["top", "outerwear", "shorts", "trousers", "skirt", "dress"] for name in yolo_model.names.values()):
        use_garment_mappings = True
    
    filter_color = None
    filter_class = None
    if filter_text:
        if use_garment_mappings:
            filter_color, filter_class = parse_filter_text(filter_text, class_mappings=GARMENT_CLASS_MAPPINGS)
        else:
            filter_color, filter_class = parse_filter_text(filter_text, class_mappings=COCO_CLASS_MAPPINGS)
        
        print(f"\nFilter: '{filter_text}'")
        if filter_color:
            print(f"  - Color filter: {filter_color}")
        if filter_class:
            print(f"  - Class filter: {filter_class}")
        if not filter_color and not filter_class:
            print(f"  - Warning: Could not parse filter, showing all detections")
    else:
        print("\nNo filter - showing all detected objects")
    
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
    print(f"\nUsing camera index {CAMERA_INDEX}. Press 'q' to quit.")
    print("Tip: You can change the filter by setting FILTER_TEXT environment variable")
    print("\nHow it works:")
    print("  1. YOLO detects all objects in the frame")
    print("  2. Objects are filtered by your text (color and/or class)")
    print("  3. SAM segments only the matching objects with precise masks")
    
    # Check if recording is enabled
    record_video = os.environ.get("RECORD_VIDEO", "0") == "1"
    video_writer = None
    video_path = None
    # Use video quality settings for recording
    width, height = video_width, video_height
    fps = video_fps
    if record_video:
        video_path = os.environ.get("RECORD_VIDEO_PATH", "output.mp4")
        codecs = [
            ('H264', cv2.VideoWriter_fourcc(*'H264')),
            ('avc1', cv2.VideoWriter_fourcc(*'avc1')),
            ('X264', cv2.VideoWriter_fourcc(*'X264')),
            ('mp4v', cv2.VideoWriter_fourcc(*'mp4v')),
            ('MJPG', cv2.VideoWriter_fourcc(*'MJPG')),
        ]
        for codec_name, fourcc in codecs:
            video_writer = cv2.VideoWriter(video_path, fourcc, fps, (width, height))
            if video_writer.isOpened():
                print(f"Recording to: {video_path} (codec: {codec_name})")
                break
            else:
                if video_writer:
                    video_writer.release()
                video_writer = None
        if video_writer is None:
            print("Error: Could not initialize video writer. Recording disabled.")
            record_video = False
    
    # Set up signal handler
    def signal_handler(sig, frame):
        print("\n\nShutting down gracefully...")
        cleanup_resources(cap, video_writer, video_path)
        sys.exit(0)
    
    signal.signal(signal.SIGINT, signal_handler)
    signal.signal(signal.SIGTERM, signal_handler)
    
    # Cache for SAM image (only update when frame changes significantly)
    last_frame_hash = None
    
    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                print("Error: Failed to read frame from camera.")
                break
            
            h_frame, w_frame = frame.shape[:2]
            
            # YOLO detection
            results = yolo_model(frame, verbose=False)
            result = results[0]
            
            annotated_frame = frame.copy()
            boxes = result.boxes
            
            # Count matching objects
            matching_count = 0
            
            if boxes is not None and len(boxes) > 0:
                # Update SAM image if frame changed
                frame_hash = hash(frame.tobytes())
                if frame_hash != last_frame_hash:
                    sam_predictor.set_image(frame)
                    last_frame_hash = frame_hash
                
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
                    class_name = yolo_model.names.get(cls_id, str(cls_id))
                    
                    # Get initial color from bounding box (before SAM)
                    center_x = (x1 + x2) // 2
                    center_y = (y1 + y2) // 2
                    # Sample a small region around center
                    sample_size = 20
                    sample_x1 = max(0, center_x - sample_size)
                    sample_x2 = min(w_frame, center_x + sample_size)
                    sample_y1 = max(0, center_y - sample_size)
                    sample_y2 = min(h_frame, center_y + sample_size)
                    sample_region = frame[sample_y1:sample_y2, sample_x1:sample_x2]
                    if sample_region.size > 0:
                        sample_pixels = sample_region.reshape(-1, 3)
                        lab_mean = lab_color_from_pixels(sample_pixels)
                        if lab_mean:
                            L_mean, a_mean, b_mean = lab_mean
                            initial_color_name = color_name_from_lab(L_mean, a_mean, b_mean)
                        else:
                            initial_color_name = "unknown"
                    else:
                        initial_color_name = "unknown"
                    
                    # Apply filter if specified
                    if not matches_filter(initial_color_name, class_name, filter_color, filter_class):
                        continue  # Skip this detection
                    
                    matching_count += 1
                    
                    # Use YOLO box as prompt for SAM
                    input_box = np.array([x1, y1, x2, y2])
                    try:
                        masks, scores, logits = sam_predictor.predict(
                            point_coords=None,
                            point_labels=None,
                            box=input_box,
                            multimask_output=False,
                        )
                        sam_mask = masks[0]
                        
                        # Get color from SAM mask (more accurate)
                        color_name, bgr_color = get_color_name_from_mask(frame, sam_mask)
                        
                        # Resize mask to frame size
                        if sam_mask.shape != (h_frame, w_frame):
                            mask_resized = cv2.resize(
                                sam_mask.astype(np.uint8), (w_frame, h_frame), interpolation=cv2.INTER_NEAREST
                            ) > 0.5
                        else:
                            mask_resized = sam_mask > 0.5
                        
                        # Create colored mask overlay
                        colored_mask = np.zeros_like(annotated_frame)
                        colored_mask[mask_resized] = bgr_color
                        annotated_frame = cv2.addWeighted(annotated_frame, 0.6, colored_mask, 0.4, 0)
                        
                        # Draw mask contour in red
                        contours, _ = cv2.findContours(
                            mask_resized.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
                        )
                        cv2.drawContours(annotated_frame, contours, -1, (0, 0, 255), 3)  # Red color, thicker line
                        
                        # Draw bounding box
                        cv2.rectangle(annotated_frame, (x1, y1), (x2, y2), bgr_color, 2)
                        
                        # Label text
                        label = f"{class_name} ({color_name}) {conf:.2f}"
                        
                        # Text background and text
                        (tw, th), _ = cv2.getTextSize(
                            label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2
                        )
                        text_y = max(th + 6, y1)
                        bg_tl = (x1, text_y - th - 6)
                        bg_br = (x1 + tw + 4, text_y)
                        
                        # Choose contrasting text color
                        text_color = (255, 255, 255) if sum(bgr_color) < 400 else (0, 0, 0)
                        
                        # Background in object color
                        cv2.rectangle(annotated_frame, bg_tl, bg_br, bgr_color, -1)
                        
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
                    except Exception as e:
                        print(f"Error processing SAM mask: {e}")
                        # Fallback to YOLO box only
                        cv2.rectangle(annotated_frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
            
            # Add filter status and matching count
            status_text = f"Filter: {filter_text if filter_text else 'None'} | Matching: {matching_count}"
            cv2.putText(
                annotated_frame,
                status_text,
                (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 255),
                2,
                cv2.LINE_AA
            )
            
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
            
            # Write frame to video if recording
            if video_writer is not None and video_writer.isOpened():
                if annotated_frame.shape[:2] != (height, width):
                    annotated_frame = cv2.resize(annotated_frame, (width, height))
                video_writer.write(annotated_frame)
            
            window_title = "SAM Text-Interactive Segmentation"
            if record_video:
                window_title += " [RECORDING]"
            cv2.imshow(window_title, annotated_frame)
            
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    except KeyboardInterrupt:
        print("\n\nInterrupted by user...")
    except Exception as e:
        print(f"\n\nError occurred: {e}")
        import traceback
        traceback.print_exc()
    finally:
        cleanup_resources(cap, video_writer, video_path)


if __name__ == "__main__":
    main()


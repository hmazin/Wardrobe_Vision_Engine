"""
SAM2 Live Video Segmentation
Real-time segmentation using the latest SAM (Segment Anything Model) with automatic object detection.
Uses YOLO for fast object detection, then SAM for precise segmentation.
Optimized for live video with frame skipping and efficient processing.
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

# Frame skipping for performance (process every Nth frame)
# Default: process every 3rd frame for better performance
FRAME_SKIP = 3

# Color identification functions (reused from other scripts)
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
            print(f"\nSAM checkpoint not found for {model_type}.")
            print(f"Please download {checkpoint_name} from:")
            print("https://github.com/facebookresearch/segment-anything#model-checkpoints")
            print(f"Place it in one of: {[str(p) for p in possible_paths]}")
            raise FileNotFoundError(f"SAM checkpoint not found: {checkpoint_name}")
    
    print(f"Loading SAM model: {model_type} from {checkpoint_path}")
    sam = sam_model_registry[model_type](checkpoint=checkpoint_path)
    device = "cuda" if os.environ.get("CUDA_VISIBLE_DEVICES") else "cpu"
    sam.to(device=device)
    predictor = SamPredictor(sam)
    return predictor


def cleanup_resources(cap, video_writer, video_path=None):
    """Clean up camera and video writer resources."""
    if cap is not None:
        cap.release()
    if video_writer is not None:
        video_writer.release()
        if video_path:
            print(f"Recording saved to: {video_path}")
    cv2.destroyAllWindows()


def main():
    if not SAM_AVAILABLE:
        print("Error: segment-anything is not installed.")
        print("Please install with: pip install segment-anything")
        return
    
    print("\n" + "="*60)
    print("SAM2 Live Video Segmentation")
    print("="*60)
    print("\nUses YOLO for fast detection + SAM for precise segmentation.")
    print("Optimized for real-time performance with frame skipping.")
    print("="*60 + "\n")
    
    # Load YOLO model
    yolo_model_path = os.environ.get("YOLO_MODEL_PATH", "yolov8x.pt")
    print(f"Loading YOLO model from: {yolo_model_path}")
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
    
    # Parse filter text if provided
    filter_text = os.environ.get("FILTER_TEXT", "").strip()
    filter_color = None
    filter_class = None
    
    # Check if running interactively
    is_interactive = sys.stdin.isatty()
    
    if not filter_text:
        if is_interactive:
            print("\nEnter a text description to filter objects.")
            print("Examples:")
            print("  - 'red t-shirt' (for garment detection)")
            print("  - 'blue dress'")
            print("  - 'person' (for general object detection)")
            print("  - 'red' (any red object)")
            print("\nLeave empty to show all objects.")
            filter_text = input("\nEnter filter text (or press Enter for all): ").strip()
        else:
            print("\nNo filter text - showing all detected objects")
    
    # Determine which class mappings to use
    use_garment_mappings = False
    if "garment" in yolo_model_path.lower() or any(name in ["top", "outerwear", "shorts", "trousers", "skirt", "dress"] for name in yolo_model.names.values()):
        use_garment_mappings = True
    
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
    
    # Get resolution and FPS from environment (with low defaults for performance)
    video_width = int(os.environ.get("VIDEO_WIDTH", "640"))  # Default: 640 (low for performance)
    video_height = int(os.environ.get("VIDEO_HEIGHT", "480"))  # Default: 480 (low for performance)
    video_fps = int(os.environ.get("VIDEO_FPS", "15"))  # Default: 15 FPS (low for performance)
    
    print(f"Video settings: {video_width}x{video_height} @ {video_fps} FPS (low defaults for better performance)")
    
    # Get camera index from environment variable or use default
    camera_index = int(os.environ.get("CAMERA_INDEX", str(CAMERA_INDEX)))
    
    # Open camera
    cap = cv2.VideoCapture(camera_index, cv2.CAP_V4L2)
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, video_width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, video_height)
    cap.set(cv2.CAP_PROP_FPS, video_fps)
    
    if not cap.isOpened():
        print(f"Error: Could not open camera at index {camera_index}")
        return
    
    # Get frame skip from environment (can be overridden)
    frame_skip = int(os.environ.get("FRAME_SKIP", str(FRAME_SKIP)))
    
    print(f"\nUsing camera index {camera_index}. Press 'q' to quit.")
    print(f"Processing every {frame_skip} frame(s) for better performance.")
    
    # Get actual resolution from camera (may differ from requested)
    actual_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or video_width
    actual_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or video_height
    actual_fps = int(cap.get(cv2.CAP_PROP_FPS)) or video_fps
    
    # Read a test frame to get actual dimensions
    ret, test_frame = cap.read()
    if ret and test_frame is not None:
        actual_height, actual_width = test_frame.shape[:2]
    
    print(f"Actual camera resolution: {actual_width}x{actual_height} @ {actual_fps} FPS")
    
    # Check if recording is enabled
    record_video = os.environ.get("RECORD_VIDEO", "0") == "1"
    video_writer = None
    video_path = None
    # Use video quality settings for recording (not camera's actual resolution)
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
    frame_count = 0
    
    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                print("Error: Failed to read frame from camera.")
                break
            
            h_frame, w_frame = frame.shape[:2]
            annotated_frame = frame.copy()
            
            # Process every Nth frame for performance
            if frame_count % frame_skip == 0:
                # YOLO detection
                results = yolo_model(frame, verbose=False)
                result = results[0]
                boxes = result.boxes
                
                # Update SAM image if frame changed
                frame_hash = hash(frame.tobytes())
                if frame_hash != last_frame_hash:
                    sam_predictor.set_image(frame)
                    last_frame_hash = frame_hash
                
                matching_count = 0
                
                if boxes is not None and len(boxes) > 0:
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
                        
                        # Get initial color from bounding box
                        center_x = (x1 + x2) // 2
                        center_y = (y1 + y2) // 2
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
                        if filter_text and not matches_filter(initial_color_name, class_name, filter_color, filter_class):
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
                            
                            # Draw mask contour
                            contours, _ = cv2.findContours(
                                mask_resized.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
                            )
                            cv2.drawContours(annotated_frame, contours, -1, bgr_color, 2)
                            
                            # Draw bounding box
                            cv2.rectangle(annotated_frame, (x1, y1), (x2, y2), bgr_color, 2)
                            
                            # Check if color should be shown
                            show_color = os.environ.get("SHOW_COLOR", "1") == "1"
                            
                            # Build label text
                            if show_color:
                                label = f"{class_name} ({color_name}) {conf:.2f}"
                            else:
                                label = f"{class_name} {conf:.2f}"
                            
                            # Text background and text
                            (tw, th), _ = cv2.getTextSize(
                                label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2
                            )
                            text_y = max(th + 6, y1)
                            cv2.rectangle(
                                annotated_frame,
                                (x1, text_y - th - 6),
                                (x1 + tw + 6, text_y + 3),
                                bgr_color,
                                -1,
                            )
                            cv2.putText(
                                annotated_frame,
                                label,
                                (x1 + 3, text_y),
                                cv2.FONT_HERSHEY_SIMPLEX,
                                0.6,
                                (255, 255, 255),
                                2,
                            )
                        except Exception as e:
                            print(f"Error in SAM prediction: {e}")
                            continue
                
                # Show count
                if filter_text:
                    count_text = f"Matching objects: {matching_count}"
                else:
                    count_text = f"Objects detected: {matching_count}"
                cv2.putText(
                    annotated_frame,
                    count_text,
                    (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (0, 255, 0),
                    2,
                )
            
            frame_count += 1
            
            # Write frame to video if recording
            if video_writer is not None and video_writer.isOpened():
                if annotated_frame.shape[:2] != (height, width):
                    annotated_frame = cv2.resize(annotated_frame, (width, height))
                video_writer.write(annotated_frame)
            
            # Add quit instruction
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
            
            # Show the annotated frame
            window_title = f"SAM2 Live - Camera {camera_index}"
            if record_video:
                window_title += " [RECORDING]"
            cv2.imshow(window_title, annotated_frame)
            
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
    
    except KeyboardInterrupt:
        print("\nInterrupted by user")
    except Exception as e:
        print(f"Error during processing: {e}")
        import traceback
        traceback.print_exc()
    finally:
        cleanup_resources(cap, video_writer, video_path)


if __name__ == "__main__":
    main()


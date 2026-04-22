"""
FastSAM Live Video Segmentation
Real-time segmentation using FastSAM with text-based filtering.
FastSAM is much faster than regular SAM, making it suitable for live video.
"""

import cv2
import numpy as np
import os
import signal
import sys
from pathlib import Path
from wardrobe_vision_engine.core.filter_text_parser import parse_filter_text, matches_filter, COCO_CLASS_MAPPINGS, GARMENT_CLASS_MAPPINGS

# Try to import FastSAM with compatibility workaround
FASTSAM_AVAILABLE = False
try:
    # Workaround for ultralytics compatibility issue
    # FastSAM expects ultralytics.yolo.cfg which doesn't exist in newer versions
    import ultralytics
    # Try to create a compatibility shim if needed
    try:
        from fastsam import FastSAM, FastSAMPrompt
        import torch
        FASTSAM_AVAILABLE = True
    except (ImportError, ModuleNotFoundError) as e:
        error_msg = str(e)
        if "ultralytics.yolo" in error_msg:
            # Try to patch the import
            try:
                # Create a compatibility shim
                import ultralytics.cfg as cfg_module
                import ultralytics
                # Try to make ultralytics.yolo.cfg available
                if not hasattr(ultralytics, 'yolo'):
                    class YOLOShim:
                        cfg = cfg_module
                    ultralytics.yolo = YOLOShim()
                
                # Try import again
                from fastsam import FastSAM, FastSAMPrompt
                import torch
                FASTSAM_AVAILABLE = True
            except Exception as e2:
                FASTSAM_AVAILABLE = False
                print("Error: FastSAM is incompatible with current ultralytics version.")
                print("FastSAM requires ultralytics < 8.0, but you have:", ultralytics.__version__)
                print("Please either:")
                print("  1. Downgrade ultralytics: pip install 'ultralytics<8.0'")
                print("  2. Use regular SAM instead (detect_sam_text_interactive.py)")
                print("  3. Wait for FastSAM to be updated for newer ultralytics")
        else:
            FASTSAM_AVAILABLE = False
            print("Warning: fastsam not installed. Please install with: pip install fastsam")
            print("Or from GitHub: pip install git+https://github.com/CASIA-IVA-Lab/FastSAM.git")
except Exception as e:
    FASTSAM_AVAILABLE = False
    print(f"Error checking FastSAM availability: {e}")

# Camera index
CAMERA_INDEX = 0  # adjust if needed

# Frame skipping for performance (process every Nth frame)
FRAME_SKIP = 2  # Process every 2nd frame for better performance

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


def load_fastsam_model(model_path=None):
    """Load FastSAM model."""
    if not FASTSAM_AVAILABLE:
        raise ImportError("fastsam is not installed. Please install with: pip install fastsam")
    
    # Default model paths
    if model_path is None:
        possible_paths = [
            Path.home() / ".cache" / "fastsam",
            Path.cwd() / "models",
            Path.cwd(),
        ]
        
        # Try FastSAM-s (small, fastest) first, then FastSAM-x (larger, more accurate)
        model_names = ["FastSAM-s.pt", "FastSAM-x.pt"]
        
        for model_name in model_names:
            for base_path in possible_paths:
                test_path = base_path / model_name
                if test_path.exists():
                    model_path = str(test_path)
                    break
            if model_path:
                break
        
        if model_path is None:
            # Try downloading or using default
            print("FastSAM model not found. Please download FastSAM-s.pt or FastSAM-x.pt")
            print("You can download from: https://github.com/CASIA-IVA-Lab/FastSAM")
            # Use a default path that might work
            model_path = "FastSAM-s.pt"
    
    print(f"Loading FastSAM model from: {model_path}")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = FastSAM(model_path)
    model.to(device)
    return model, device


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
    if not FASTSAM_AVAILABLE:
        print("\n" + "="*60)
        print("FastSAM is not available")
        print("="*60)
        print("\nFastSAM has compatibility issues with ultralytics 8.x")
        print("Your current ultralytics version is incompatible with FastSAM.")
        print("\nOptions:")
        print("  1. Use regular SAM instead:")
        print("     - Run 'SAM Text-Interactive Segmentation' from GUI")
        print("     - This works with your current setup")
        print("\n  2. Downgrade ultralytics (may break other scripts):")
        print("     pip install 'ultralytics<8.0'")
        print("     Then reinstall fastsam")
        print("\n  3. Wait for FastSAM to be updated for ultralytics 8.x")
        print("="*60 + "\n")
        return
    
    print("\n" + "="*60)
    print("FastSAM Live Video Segmentation")
    print("="*60)
    print("\nFastSAM automatically segments all objects in the frame.")
    print("Use text filtering to show only objects matching your description.")
    print("="*60 + "\n")
    
    # Load FastSAM model
    model_path = os.environ.get("FASTSAM_MODEL_PATH", None)
    try:
        fastsam_model, device = load_fastsam_model(model_path)
    except Exception as e:
        print(f"Error loading FastSAM model: {e}")
        return
    
    # Get filter text from environment or prompt user
    filter_text = os.environ.get("FILTER_TEXT", "").strip()
    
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
            # Non-interactive mode - show all objects
            print("\nNo filter text - showing all detected objects")
    
    # Parse filter text
    filter_color = None
    filter_class = None
    use_garment_mappings = False
    
    if filter_text:
        # Try to determine if we should use garment mappings
        # This is a heuristic - in practice, you might want to check the model
        if any(word in filter_text.lower() for word in ["shirt", "dress", "top", "trousers", "skirt", "garment"]):
            use_garment_mappings = True
        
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
            print(f"  - Warning: Could not parse filter, showing all objects")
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
    print(f"Processing every {FRAME_SKIP} frame(s) for better performance.")
    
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
    
    # Initialize FastSAM prompt processor
    prompt_process = FastSAMPrompt(None, fastsam_model, device=device)
    
    # Frame counter for skipping
    frame_count = 0
    last_results = None  # Cache last results for skipped frames
    
    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                print("Error: Failed to read frame from camera.")
                break
            
            h_frame, w_frame = frame.shape[:2]
            annotated_frame = frame.copy()
            
            # Process every Nth frame for performance
            if frame_count % FRAME_SKIP == 0:
                # Run FastSAM inference
                everything_results = fastsam_model(frame, device=device, retina_masks=True, imgsz=1024, conf=0.4, iou=0.9)
                prompt_process = FastSAMPrompt(frame, everything_results, device=device)
                
                # Get all masks and boxes
                last_results = everything_results
            else:
                # Use cached results for skipped frames
                if last_results is not None:
                    everything_results = last_results
                    prompt_process = FastSAMPrompt(frame, everything_results, device=device)
                else:
                    frame_count += 1
                    continue
            
            frame_count += 1
            
            # Extract results
            if hasattr(everything_results, 'masks') and everything_results.masks is not None:
                masks = everything_results.masks.data.cpu().numpy()
                boxes = everything_results.boxes.data.cpu().numpy() if hasattr(everything_results, 'boxes') else None
                
                matching_count = 0
                
                # Process each detected object
                for i, mask in enumerate(masks):
                    # Resize mask to frame size
                    if mask.shape != (h_frame, w_frame):
                        mask_resized = cv2.resize(mask.astype(np.uint8), (w_frame, h_frame), interpolation=cv2.INTER_NEAREST) > 0.5
                    else:
                        mask_resized = mask > 0.5
                    
                    # Get color from mask
                    color_name, bgr_color = get_color_name_from_mask(frame, mask_resized)
                    
                    # Get bounding box if available
                    if boxes is not None and i < len(boxes):
                        x1, y1, x2, y2 = int(boxes[i][0]), int(boxes[i][1]), int(boxes[i][2]), int(boxes[i][3])
                        conf = float(boxes[i][4]) if len(boxes[i]) > 4 else 0.0
                    else:
                        # Calculate bounding box from mask
                        coords = np.column_stack(np.where(mask_resized))
                        if len(coords) == 0:
                            continue
                        y1, x1 = coords.min(axis=0)
                        y2, x2 = coords.max(axis=0)
                        conf = 0.5  # Default confidence
                    
                    # Clamp coordinates
                    x1 = max(0, min(x1, w_frame - 1))
                    x2 = max(0, min(x2, w_frame - 1))
                    y1 = max(0, min(y1, h_frame - 1))
                    y2 = max(0, min(y2, h_frame - 1))
                    
                    if x2 <= x1 or y2 <= y1:
                        continue
                    
                    # For class name, we'll use a generic "object" since FastSAM doesn't provide classes
                    # In a real implementation, you might combine with YOLO for class detection
                    class_name = "object"
                    
                    # Apply filter if specified
                    if filter_text and not matches_filter(color_name, class_name, filter_color, filter_class):
                        continue  # Skip this object
                    
                    matching_count += 1
                    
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
            window_title = f"FastSAM Live - Camera {CAMERA_INDEX}"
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


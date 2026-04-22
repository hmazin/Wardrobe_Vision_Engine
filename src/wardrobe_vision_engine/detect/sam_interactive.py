"""
SAM (Segment Anything Model) Interactive Segmentation
Interactive segmentation using Meta's SAM with click and box prompts.
"""

import cv2
import numpy as np
import os
import signal
import sys
from pathlib import Path

# Try to import SAM
try:
    from segment_anything import sam_model_registry, SamPredictor
    SAM_AVAILABLE = True
except ImportError:
    SAM_AVAILABLE = False
    print("Warning: segment-anything not installed. Please install with: pip install segment-anything")

# Camera index
CAMERA_INDEX = 0  # adjust if needed

# Color identification functions (reused from detect_garment.py)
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


class SAMInteractive:
    """Interactive SAM segmentation handler."""
    
    def __init__(self, predictor, window_name="SAM Interactive"):
        self.predictor = predictor
        self.window_name = window_name
        self.points = []  # List of (x, y, label) where label=1 for positive, 0 for negative
        self.labels = []  # List of labels (1=positive, 0=negative)
        self.box = None  # (x1, y1, x2, y2) bounding box
        self.drawing_box = False
        self.box_start = None
        self.mask = None
        self.current_frame = None
        self.image_set = False
        
    def mouse_callback(self, event, x, y, flags, param):
        """Handle mouse events."""
        if event == cv2.EVENT_LBUTTONDOWN:
            # Left click: add positive point
            self.points.append([x, y])
            self.labels.append(1)
            self.update_mask()
        elif event == cv2.EVENT_RBUTTONDOWN:
            # Right click: add negative point
            self.points.append([x, y])
            self.labels.append(0)
            self.update_mask()
        elif event == cv2.EVENT_MBUTTONDOWN:
            # Middle click: clear all
            self.points = []
            self.labels = []
            self.box = None
            self.mask = None
        elif event == cv2.EVENT_MOUSEMOVE and flags & cv2.EVENT_FLAG_LBUTTON:
            # Drawing box
            if not self.drawing_box:
                self.drawing_box = True
                self.box_start = (x, y)
            # Update box end point
            if self.box_start:
                x1, y1 = self.box_start
                x2, y2 = x, y
                self.box = [min(x1, x2), min(y1, y2), max(x1, x2), max(y1, y2)]
                self.update_mask()
        elif event == cv2.EVENT_LBUTTONUP:
            # Finish drawing box
            if self.drawing_box:
                self.drawing_box = False
                self.update_mask()
    
    def set_image(self, image):
        """Set the image for SAM predictor."""
        if not self.image_set or not np.array_equal(self.current_frame, image):
            self.predictor.set_image(image)
            self.current_frame = image.copy()
            self.image_set = True
    
    def update_mask(self):
        """Update segmentation mask based on current points and box."""
        if not self.image_set or self.current_frame is None:
            return
        
        try:
            input_points = np.array(self.points) if self.points else None
            input_labels = np.array(self.labels) if self.labels else None
            input_box = np.array(self.box) if self.box else None
            
            # If we have points or box, predict mask
            if (input_points is not None and len(input_points) > 0) or input_box is not None:
                masks, scores, logits = self.predictor.predict(
                    point_coords=input_points,
                    point_labels=input_labels,
                    box=input_box,
                    multimask_output=False,
                )
                self.mask = masks[0]
            else:
                self.mask = None
        except Exception as e:
            print(f"Error updating mask: {e}")
            self.mask = None
    
    def draw_overlay(self, frame):
        """Draw points, box, and mask overlay on frame."""
        overlay = frame.copy()
        
        # Draw mask if available
        if self.mask is not None:
            # Resize mask to frame size
            h, w = frame.shape[:2]
            if self.mask.shape != (h, w):
                mask_resized = cv2.resize(
                    self.mask.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST
                ) > 0.5
            else:
                mask_resized = self.mask > 0.5
            
            # Get color from mask
            color_name, bgr_color = get_color_name_from_mask(frame, mask_resized)
            
            # Create colored mask overlay
            colored_mask = np.zeros_like(overlay)
            colored_mask[mask_resized] = bgr_color
            
            # Blend with original
            overlay = cv2.addWeighted(overlay, 0.6, colored_mask, 0.4, 0)
            
            # Draw mask contour
            contours, _ = cv2.findContours(
                mask_resized.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
            )
            cv2.drawContours(overlay, contours, -1, bgr_color, 2)
            
            # Add color label
            if len(contours) > 0:
                M = cv2.moments(contours[0])
                if M["m00"] != 0:
                    cx = int(M["m10"] / M["m00"])
                    cy = int(M["m01"] / M["m00"])
                    label = f"{color_name}"
                    cv2.putText(
                        overlay, label, (cx - 30, cy),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, bgr_color, 2
                    )
        
        # Draw points
        for i, (x, y) in enumerate(self.points):
            color = (0, 255, 0) if self.labels[i] == 1 else (0, 0, 255)
            cv2.circle(overlay, (x, y), 5, color, -1)
            cv2.circle(overlay, (x, y), 8, color, 2)
        
        # Draw box
        if self.box is not None:
            x1, y1, x2, y2 = self.box
            cv2.rectangle(overlay, (x1, y1), (x2, y2), (255, 255, 0), 2)
        
        return overlay


def load_sam_model(model_type="vit_b", checkpoint_path=None):
    """Load SAM model."""
    if not SAM_AVAILABLE:
        raise ImportError("segment-anything is not installed")
    
    # Default checkpoint paths
    default_checkpoints = {
        "vit_h": "sam_vit_h_4b8939.pth",
        "vit_l": "sam_vit_l_0b3195.pth",
        "vit_b": "sam_vit_b_01ec64.pth"
    }
    
    # Determine checkpoint path
    if checkpoint_path is None:
        # Try to find in common locations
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
            # Use default name, will need to be downloaded
            checkpoint_path = checkpoint_name
            print(f"Warning: SAM checkpoint not found. Please download {checkpoint_name}")
            print(f"From: https://dl.fbaipublicfiles.com/segment_anything/{checkpoint_name}")
    
    # Load model
    sam = sam_model_registry[model_type](checkpoint=checkpoint_path)
    
    # Move to GPU if available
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
    
    # Get SAM model type from environment or use default
    model_type = os.environ.get("SAM_MODEL_TYPE", "vit_b")
    sam_checkpoint = os.environ.get("SAM_CHECKPOINT_PATH", None)
    
    print(f"Loading SAM model: {model_type}")
    try:
        predictor = load_sam_model(model_type, sam_checkpoint)
    except Exception as e:
        print(f"Error loading SAM model: {e}")
        print("\nPlease download SAM checkpoint files from:")
        print("https://github.com/facebookresearch/segment-anything#model-checkpoints")
        return
    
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
    print(f"Using camera index {CAMERA_INDEX}")
    print("Controls:")
    print("  Left click: Add positive point (segment this)")
    print("  Right click: Add negative point (exclude this)")
    print("  Middle click: Clear all points/box")
    print("  Drag with left button: Draw bounding box")
    print("  Press 'q' to quit")
    
    # Check if recording is enabled
    record_video = os.environ.get("RECORD_VIDEO", "0") == "1"
    video_writer = None
    video_path = None
    width, height = 1280, 720
    if record_video:
        video_path = os.environ.get("RECORD_VIDEO_PATH", "output.mp4")
        fps = 30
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
    
    # Create interactive handler
    window_name = "SAM Interactive Segmentation"
    if record_video:
        window_name += " [RECORDING]"
    
    sam_interactive = SAMInteractive(predictor, window_name)
    cv2.namedWindow(window_name)
    cv2.setMouseCallback(window_name, sam_interactive.mouse_callback)
    
    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                print("Error: Failed to read frame from camera.")
                break
            
            # Set image for SAM (only when frame changes)
            sam_interactive.set_image(frame)
            
            # Draw overlay
            annotated_frame = sam_interactive.draw_overlay(frame)
            
            # Add instructions
            cv2.putText(
                annotated_frame, "Left: +point, Right: -point, Middle: clear, Drag: box, Q: quit",
                (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2
            )
            
            # Write frame to video if recording
            if video_writer is not None and video_writer.isOpened():
                if annotated_frame.shape[:2] != (height, width):
                    annotated_frame = cv2.resize(annotated_frame, (width, height))
                video_writer.write(annotated_frame)
            
            cv2.imshow(window_name, annotated_frame)
            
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


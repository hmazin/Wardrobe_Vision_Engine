"""
SAM3 Text-Interactive Segmentation
Uses Meta's SAM3 (Segment Anything Model 3) with direct text prompts.
No YOLO needed - SAM3 understands text directly!
"""

import cv2
import numpy as np
import os
import signal
import sys
from pathlib import Path
import torch

# Try to import SAM3
try:
    import sam3
    from sam3.model_builder import build_sam3_image_model
    from sam3.model.sam3_image_processor import Sam3Processor
    SAM3_AVAILABLE = True
except ImportError as e:
    SAM3_AVAILABLE = False
    print(f"Warning: SAM3 not available: {e}")
    print("Please install SAM3: cd sam3 && pip install -e .")

# Camera index
CAMERA_INDEX = 0

# Color identification functions (for displaying colors)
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
    if not SAM3_AVAILABLE:
        print("Error: SAM3 is not installed.")
        print("Please install SAM3:")
        print("  cd sam3 && pip install -e .")
        return
    
    print("\n" + "="*60)
    print("SAM3 Text-Interactive Segmentation")
    print("="*60)
    print("\nSAM3 understands text directly - no YOLO needed!")
    print("Enter a text description and SAM3 will segment matching objects.")
    print("="*60 + "\n")
    
    # Get text prompt from environment or prompt user
    text_prompt = os.environ.get("FILTER_TEXT", "").strip()
    
    # Check if running interactively (has TTY)
    import sys
    is_interactive = sys.stdin.isatty()
    
    if not text_prompt:
        if is_interactive:
            print("\nEnter a text description to segment objects.")
            print("Examples:")
            print("  - 'red t-shirt'")
            print("  - 'person'")
            print("  - 'shoe'")
            print("  - 'blue dress'")
            print("  - 'car'")
            print("\nLeave empty to segment all objects (may be slow).")
            text_prompt = input("\nEnter text prompt (or press Enter for all): ").strip()
        else:
            # Non-interactive mode (e.g., from GUI) - use default or skip
            print("\nNo text prompt provided. Using default: 'person'")
            print("(Tip: Set FILTER_TEXT environment variable or use GUI filter field)")
            text_prompt = "person"  # Default to person detection
    
    if not text_prompt:
        if is_interactive:
            print("\nWarning: No text prompt provided. This may segment all objects.")
            print("Consider providing a specific text prompt for better results.")
            use_prompt = input("Continue anyway? (y/n): ").strip().lower()
            if use_prompt != 'y':
                return
            text_prompt = None
        else:
            # Non-interactive: use default
            print("\nNo text prompt - using default: 'person'")
            text_prompt = "person"
    
    # Load SAM3 model
    print("\nLoading SAM3 model...")
    print("Note: First run will download model checkpoints from Hugging Face.")
    print("This may take a few minutes and requires ~2GB download.")
    print("You may need to authenticate: huggingface-cli login")
    print("\nStep 1: Finding BPE file...")
    
    try:
        # Get BPE path - try multiple locations
        bpe_path = None
        
        # Try 1: sam3/sam3/assets/ (actual location in cloned repo)
        project_root = Path(__file__).parent
        bpe_path = project_root / "sam3" / "sam3" / "assets" / "bpe_simple_vocab_16e6.txt.gz"
        
        if not bpe_path.exists():
            # Try 2: sam3/assets/ (alternative location)
            bpe_path = project_root / "sam3" / "assets" / "bpe_simple_vocab_16e6.txt.gz"
        
        if not bpe_path.exists():
            # Try 3: Check if sam3 is installed and find its location
            try:
                import sys
                for path in sys.path:
                    test_path = Path(path) / "sam3" / "assets" / "bpe_simple_vocab_16e6.txt.gz"
                    if test_path.exists():
                        bpe_path = test_path
                        break
                    # Also try sam3/sam3/assets/
                    test_path2 = Path(path) / "sam3" / "sam3" / "assets" / "bpe_simple_vocab_16e6.txt.gz"
                    if test_path2.exists():
                        bpe_path = test_path2
                        break
            except:
                pass
        
        if not bpe_path or not bpe_path.exists():
            print(f"Warning: BPE file not found. Tried:")
            print(f"  - {project_root / 'sam3' / 'sam3' / 'assets' / 'bpe_simple_vocab_16e6.txt.gz'}")
            print(f"  - {project_root / 'sam3' / 'assets' / 'bpe_simple_vocab_16e6.txt.gz'}")
            print("Trying to build model without explicit BPE path...")
            bpe_path = None
        else:
            print(f"Found BPE file at: {bpe_path}")
        
        # Turn on tfloat32 for Ampere GPUs
        print("Step 2: Configuring PyTorch...")
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        
        # Build model
        print("Step 3: Building SAM3 model (this may download checkpoints)...")
        if bpe_path and bpe_path.exists():
            model = build_sam3_image_model(bpe_path=str(bpe_path))
        else:
            model = build_sam3_image_model()
        
        print("Step 4: Creating processor...")
        processor = Sam3Processor(model, confidence_threshold=0.5)
        print("✓ SAM3 model loaded successfully!")
        
    except Exception as e:
        print(f"Error loading SAM3 model: {e}")
        print("\nTroubleshooting:")
        print("1. Make sure you have requested access to SAM3 checkpoints:")
        print("   https://huggingface.co/facebook/sam3")
        print("2. Authenticate with Hugging Face:")
        print("   huggingface-cli login")
        print("3. The model will be downloaded automatically on first use.")
        import traceback
        traceback.print_exc()
        return
    
    # Get video quality settings from environment (with defaults)
    video_width = int(os.environ.get("VIDEO_WIDTH", "1280"))
    video_height = int(os.environ.get("VIDEO_HEIGHT", "720"))
    video_fps = int(os.environ.get("VIDEO_FPS", "30"))
    
    print(f"Video settings: {video_width}x{video_height} @ {video_fps} FPS")
    
    # Open camera
    print(f"\nOpening camera at index {CAMERA_INDEX}...")
    try:
        cap = cv2.VideoCapture(CAMERA_INDEX, cv2.CAP_V4L2)
        if not cap.isOpened():
            # Try without V4L2 backend
            print("V4L2 backend failed, trying default backend...")
            cap = cv2.VideoCapture(CAMERA_INDEX)
        
        if not cap.isOpened():
            print(f"Error: Could not open camera at index {CAMERA_INDEX}")
            return
        
        # Set camera properties (may fail on some cameras, that's OK)
        try:
            cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, video_width)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, video_height)
            cap.set(cv2.CAP_PROP_FPS, video_fps)
        except:
            print("Warning: Could not set all camera properties, using defaults")
        
        # Get actual camera resolution (may differ from requested)
        actual_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or video_width
        actual_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or video_height
        actual_fps = int(cap.get(cv2.CAP_PROP_FPS)) or video_fps
        
        print(f"Actual camera resolution: {actual_width}x{actual_height} @ {actual_fps} FPS")
        print("Camera opened successfully!")
    except Exception as e:
        print(f"Error opening camera: {e}")
        import traceback
        traceback.print_exc()
        return
    
    print(f"\nUsing camera index {CAMERA_INDEX}. Press 'q' to quit.")
    if text_prompt:
        print(f"Text prompt: '{text_prompt}'")
    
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
    
    # Cache for SAM3 inference state (only update when frame changes significantly)
    last_frame_hash = None
    inference_state = None
    frame_count = 0
    process_every_n_frames = 5  # Process every 5th frame to reduce load
    
    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                print("Error: Failed to read frame from camera.")
                break
            
            frame_count += 1
            h_frame, w_frame = frame.shape[:2]
            should_process = (frame_count % process_every_n_frames == 0)
            
            # Update SAM3 image if frame changed (and we're processing this frame)
            if should_process:
                frame_hash = hash(frame.tobytes())
                if frame_hash != last_frame_hash:
                    try:
                        # Convert BGR to RGB for PIL
                        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                        from PIL import Image
                        pil_image = Image.fromarray(frame_rgb)
                        
                        inference_state = processor.set_image(pil_image)
                        last_frame_hash = frame_hash
                    except Exception as e:
                        print(f"\nError setting image: {e}")
                        continue
            
            annotated_frame = frame.copy()
            
            # Process with text prompt (only every N frames)
            if text_prompt and should_process and inference_state is not None:
                try:
                    # Reset prompts and set text prompt
                    processor.reset_all_prompts(inference_state)
                    output = processor.set_text_prompt(state=inference_state, prompt=text_prompt)
                    
                    masks = output.get("masks", [])
                    boxes = output.get("boxes", [])
                    scores = output.get("scores", [])
                    
                    if len(masks) > 0:
                        print(f"Found {len(masks)} object(s) matching '{text_prompt}'", end='\r')
                    
                    # Draw results
                    for i, (mask, box, score) in enumerate(zip(masks, boxes, scores)):
                        # Convert mask to numpy array
                        try:
                            if hasattr(mask, 'cpu'):
                                mask_np = mask.cpu().numpy()
                            elif hasattr(mask, 'numpy'):
                                mask_np = mask.numpy()
                            else:
                                mask_np = np.array(mask)
                            
                            # Skip if mask is empty or invalid
                            if mask_np.size == 0:
                                continue
                            
                            # Ensure mask is 2D - handle batch dimension
                            while len(mask_np.shape) > 2:
                                mask_np = mask_np.squeeze()
                            if len(mask_np.shape) == 1:
                                # If somehow 1D, skip
                                continue
                            
                            # Get actual mask dimensions
                            mask_h, mask_w = mask_np.shape[:2]
                            
                            # Resize mask to frame size if needed
                            if mask_h != h_frame or mask_w != w_frame:
                                if mask_h > 0 and mask_w > 0:
                                    mask_resized = cv2.resize(
                                        mask_np.astype(np.float32), 
                                        (w_frame, h_frame), 
                                        interpolation=cv2.INTER_NEAREST
                                    ) > 0.5
                                else:
                                    continue
                            else:
                                mask_resized = mask_np > 0.5
                        except Exception as e:
                            # Skip this mask if there's any error
                            continue
                        
                        # Get color from mask
                        color_name, bgr_color = get_color_name_from_mask(frame, mask_resized)
                        
                        # Create colored mask overlay
                        colored_mask = np.zeros_like(annotated_frame)
                        colored_mask[mask_resized] = bgr_color
                        annotated_frame = cv2.addWeighted(annotated_frame, 0.6, colored_mask, 0.4, 0)
                        
                        # Draw mask contour
                        contours, _ = cv2.findContours(
                            mask_resized.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
                        )
                        cv2.drawContours(annotated_frame, contours, -1, bgr_color, 2)
                        
                        # Draw bounding box if available
                        if box is not None:
                            if hasattr(box, 'cpu'):
                                box_np = box.cpu().numpy()
                            else:
                                box_np = np.array(box)
                            
                            # Box format: [cx, cy, w, h] normalized
                            if len(box_np) >= 4:
                                cx, cy, w, h = box_np[:4]
                                x1 = int((cx - w/2) * w_frame)
                                y1 = int((cy - h/2) * h_frame)
                                x2 = int((cx + w/2) * w_frame)
                                y2 = int((cy + h/2) * h_frame)
                                
                                cv2.rectangle(annotated_frame, (x1, y1), (x2, y2), bgr_color, 2)
                                
                                # Label
                                label = f"{text_prompt} ({color_name}) {score:.2f}"
                                (tw, th), _ = cv2.getTextSize(
                                    label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2
                                )
                                text_y = max(th + 6, y1)
                                bg_tl = (x1, text_y - th - 6)
                                bg_br = (x1 + tw + 4, text_y)
                                
                                text_color = (255, 255, 255) if sum(bgr_color) < 400 else (0, 0, 0)
                                cv2.rectangle(annotated_frame, bg_tl, bg_br, bgr_color, -1)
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
                    # Only print error once per second to avoid spam
                    import time
                    if not hasattr(main, 'last_error_time') or time.time() - main.last_error_time > 1.0:
                        print(f"\nError processing SAM3: {e}")
                        main.last_error_time = time.time()
                    # Continue with frame display even if processing fails
            
            # Add status text
            status_text = f"Prompt: {text_prompt if text_prompt else 'All objects'}"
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
            
            window_title = "SAM3 Text-Interactive Segmentation"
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


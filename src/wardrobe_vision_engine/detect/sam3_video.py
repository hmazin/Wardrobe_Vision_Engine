"""
SAM3 Video Processing
Records 10 seconds of video, then processes it with SAM3 text prompts using the proper video predictor API.
"""

import cv2
import numpy as np
import os
import sys
from pathlib import Path
from datetime import datetime

# Try to import SAM3
try:
    from sam3.model_builder import build_sam3_video_predictor
    SAM3_AVAILABLE = True
except ImportError as e:
    SAM3_AVAILABLE = False
    print(f"Warning: SAM3 not available: {e}")
    print("Please install SAM3: cd sam3 && pip install -e .")

# Camera index
CAMERA_INDEX = 0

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
    
    if mask.shape != (h_frame, w_frame):
        mask = cv2.resize(mask.astype(np.uint8), (w_frame, h_frame), interpolation=cv2.INTER_NEAREST)
        mask = mask > 0.5
    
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


def record_video(cap, output_path, duration_seconds=10, camera_index=0):
    """Record video for specified duration using ffmpeg subprocess (more reliable)."""
    print(f"\n{'='*60}")
    print(f"📹 STAGE 1: RECORDING")
    print(f"{'='*60}")
    print(f"Recording {duration_seconds} seconds of video...")
    print(f"Output: {output_path}")
    print(f"{'='*60}\n")
    
    # Get video quality settings from environment (with defaults)
    video_width = int(os.environ.get("VIDEO_WIDTH", "640"))
    video_height = int(os.environ.get("VIDEO_HEIGHT", "480"))
    video_fps = int(os.environ.get("VIDEO_FPS", "30"))
    
    # Get actual frame properties from camera (may differ from requested)
    actual_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or video_width
    actual_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or video_height
    actual_fps = int(cap.get(cv2.CAP_PROP_FPS)) or video_fps
    
    # Use video quality settings for recording (not camera's actual resolution)
    width, height = video_width, video_height
    fps = video_fps
    
    # Read a test frame to verify and get actual dimensions
    try:
        ret, test_frame = cap.read()
        if ret and test_frame is not None:
            # Use actual frame dimensions
            actual_height, actual_width = test_frame.shape[:2]
            width, height = actual_width, actual_height
        else:
            print("Warning: Could not read test frame, using camera properties")
    except Exception as e:
        print(f"Warning: Error reading test frame: {e}, using camera properties")
    
    print(f"Camera resolution: {width}x{height} @ {fps}fps")
    
    # Use a simpler approach: save frames as images, then combine with ffmpeg
    # This avoids OpenCV VideoWriter segfault issues
    output_path_str = str(output_path)
    if output_path_str.endswith('.mp4'):
        output_path_str = output_path_str.replace('.mp4', '.avi')
        output_path = Path(output_path_str)
    
    # Create temporary directory for frames
    import tempfile
    temp_dir = tempfile.mkdtemp(prefix="sam3_frames_")
    print(f"Saving frames to temporary directory: {temp_dir}")
    
    try:
        frame_files = []
    
        start_time = cv2.getTickCount()
        frame_count = 0
        consecutive_errors = 0
        max_consecutive_errors = 5
        
        # Add a small delay to let camera stabilize
        import time
        time.sleep(0.1)
        
        while True:
            try:
                # Read frame with timeout protection
                ret = False
                frame = None
                
                # Try reading with a simple approach first
                try:
                    ret, frame = cap.read()
                except Exception as read_error:
                    print(f"\nError during cap.read(): {read_error}")
                    consecutive_errors += 1
                    if consecutive_errors >= max_consecutive_errors:
                        break
                    time.sleep(0.1)  # Small delay before retry
                    continue
                
                if not ret or frame is None:
                    consecutive_errors += 1
                    if consecutive_errors >= max_consecutive_errors:
                        print(f"\nError: Failed to read {consecutive_errors} consecutive frames")
                        break
                    time.sleep(0.01)  # Small delay before retry
                    continue
                
                consecutive_errors = 0  # Reset on successful read
                
                # Validate frame more thoroughly
                if frame is None:
                    print("Warning: Frame is None, skipping...")
                    continue
                
                if not hasattr(frame, 'shape') or len(frame.shape) < 2:
                    print("Warning: Invalid frame shape, skipping...")
                    continue
                
                if frame.size == 0:
                    print("Warning: Empty frame, skipping...")
                    continue
                
                # Ensure frame is uint8
                if frame.dtype != np.uint8:
                    try:
                        frame = frame.astype(np.uint8)
                    except:
                        print("Warning: Could not convert frame to uint8, skipping...")
                        continue
                
                # Ensure frame matches video dimensions
                if frame.shape[:2] != (height, width):
                    try:
                        frame = cv2.resize(frame, (width, height))
                    except Exception as e:
                        print(f"Error resizing frame: {e}")
                        continue
            except Exception as e:
                print(f"\nError reading frame: {e}")
                consecutive_errors += 1
                if consecutive_errors >= max_consecutive_errors:
                    break
                continue
            
            # Save frame as image (much more reliable than VideoWriter)
            # Use PIL/Pillow as it's more stable than cv2.imwrite
            try:
                # Make a deep copy of the frame to avoid memory issues
                frame_copy = frame.copy()
                
                # Ensure frame is contiguous in memory
                if not frame_copy.flags['C_CONTIGUOUS']:
                    frame_copy = np.ascontiguousarray(frame_copy)
                
                # Convert BGR to RGB for PIL
                try:
                    frame_rgb = cv2.cvtColor(frame_copy, cv2.COLOR_BGR2RGB)
                except Exception as e:
                    print(f"\nWarning: Error converting BGR to RGB: {e}")
                    continue
                
                # Use PIL to save (more stable)
                try:
                    from PIL import Image
                    frame_pil = Image.fromarray(frame_rgb)
                    frame_file = os.path.join(temp_dir, f"frame_{frame_count:06d}.jpg")
                    frame_pil.save(frame_file, quality=95, optimize=False)
                    frame_files.append(frame_file)
                    frame_count += 1
                except Exception as e:
                    print(f"\nWarning: PIL save failed: {e}, trying cv2.imwrite...")
                    # Fallback to cv2.imwrite if PIL fails
                    frame_file = os.path.join(temp_dir, f"frame_{frame_count:06d}.jpg")
                    success = cv2.imwrite(frame_file, frame_copy, [cv2.IMWRITE_JPEG_QUALITY, 95])
                    if success:
                        frame_files.append(frame_file)
                        frame_count += 1
                    else:
                        print(f"\nWarning: Failed to save frame {frame_count}")
            except Exception as e:
                print(f"\nError saving frame {frame_count}: {e}")
                import traceback
                traceback.print_exc()
                # Continue anyway - don't break on first error
                if frame_count > 10:
                    print("Too many errors, stopping recording")
                    break
            
            # Calculate elapsed time
            elapsed = (cv2.getTickCount() - start_time) / cv2.getTickFrequency()
            remaining = duration_seconds - elapsed
            
            if remaining <= 0:
                break
            
            # Show progress with clear recording indicator
            progress_text = f"RECORDING: {elapsed:.1f}s / {duration_seconds}s (Remaining: {remaining:.1f}s)"
            frame_display = frame.copy()
            
            # Add red recording indicator circle
            cv2.circle(frame_display, (30, 30), 10, (0, 0, 255), -1)  # Red circle
            cv2.circle(frame_display, (30, 30), 12, (255, 255, 255), 2)  # White border
            
            # Add recording text with background
            (text_w, text_h), _ = cv2.getTextSize(progress_text, cv2.FONT_HERSHEY_SIMPLEX, 0.8, 2)
            cv2.rectangle(
                frame_display,
                (50, 10),
                (50 + text_w + 10, 10 + text_h + 10),
                (0, 0, 0),
                -1
            )
            cv2.putText(
                frame_display,
                progress_text,
                (55, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 255, 0),
                2,
                cv2.LINE_AA
            )
            
            cv2.putText(
                frame_display,
                "Press 'q' to stop early",
                (10, frame_display.shape[0] - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (255, 255, 255),
                2,
                cv2.LINE_AA
            )
            
            try:
                cv2.imshow("📹 RECORDING - SAM3 Video Processing", frame_display)
                key = cv2.waitKey(1) & 0xFF
                if key == ord('q'):
                    print("\nRecording stopped early by user")
                    break
            except Exception as e:
                # If display fails, continue recording without display
                if frame_count == 1:
                    print(f"Warning: Display failed ({e}), continuing without preview...")
                pass
            
            # Print progress every second
            if frame_count % fps == 0:
                print(f"  {elapsed:.1f}s / {duration_seconds}s ({remaining:.1f}s remaining)", end='\r')
    
    finally:
        try:
            cv2.destroyAllWindows()
        except:
            pass
    
    elapsed = (cv2.getTickCount() - start_time) / cv2.getTickFrequency()
    print(f"\n✓ Frames captured: {frame_count}")
    
    # Combine frames into video using ffmpeg
    if frame_count > 0:
        print("Combining frames into video using ffmpeg...")
        import subprocess
        
        # Create ffmpeg command to combine images
        ffmpeg_cmd = [
            'ffmpeg',
            '-y',  # Overwrite
            '-framerate', str(fps),
            '-i', os.path.join(temp_dir, 'frame_%06d.jpg'),
            '-c:v', 'libx264',
            '-preset', 'ultrafast',
            '-crf', '23',
            '-pix_fmt', 'yuv420p',
            output_path_str
        ]
        
        try:
            result = subprocess.run(
                ffmpeg_cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                check=True
            )
            print(f"✓ Video created successfully")
        except subprocess.CalledProcessError as e:
            print(f"Error creating video with ffmpeg: {e.stderr.decode()[:200]}")
            # Try with different codec
            try:
                ffmpeg_cmd_alt = [
                    'ffmpeg',
                    '-y',
                    '-framerate', str(fps),
                    '-i', os.path.join(temp_dir, 'frame_%06d.jpg'),
                    '-c:v', 'mjpeg',
                    output_path_str.replace('.avi', '.avi')
                ]
                subprocess.run(ffmpeg_cmd_alt, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
                print(f"✓ Video created with MJPEG codec")
            except:
                print("Error: Could not create video file")
                return False
        except FileNotFoundError:
            print("Error: ffmpeg not found. Please install ffmpeg.")
            return False
    
    # Clean up temporary frames
    try:
        import shutil
        shutil.rmtree(temp_dir)
    except:
        pass
    
    print(f"\n{'='*60}")
    print(f"✓ RECORDING COMPLETE")
    print(f"{'='*60}")
    print(f"Duration: {elapsed:.1f}s")
    print(f"Frames: {frame_count}")
    print(f"Saved to: {output_path}")
    print(f"{'='*60}\n")
    
    return True


def process_video_with_sam3(video_path, text_prompt, output_path):
    """Process video with SAM3 using the proper video predictor API."""
    if not SAM3_AVAILABLE:
        print("Error: SAM3 is not installed.")
        return False
    
    print(f"{'='*60}")
    print(f"🔬 STAGE 2: PROCESSING")
    print(f"{'='*60}")
    print(f"Processing video with SAM3")
    print(f"Text prompt: '{text_prompt}'")
    print(f"Input: {video_path}")
    print(f"Output: {output_path}")
    print(f"{'='*60}\n")
    
    # Load SAM3 video predictor
    print("Loading SAM3 video predictor...")
    try:
        # Get BPE path
        project_root = Path(__file__).parent
        bpe_path = project_root / "sam3" / "sam3" / "assets" / "bpe_simple_vocab_16e6.txt.gz"
        
        if not bpe_path.exists():
            bpe_path = project_root / "sam3" / "assets" / "bpe_simple_vocab_16e6.txt.gz"
        
        if not bpe_path.exists():
            print("Warning: BPE file not found, using default")
            bpe_path = None
        
        # Build video predictor
        if bpe_path and bpe_path.exists():
            video_predictor = build_sam3_video_predictor(bpe_path=str(bpe_path))
        else:
            video_predictor = build_sam3_video_predictor()
        
        print("✓ SAM3 video predictor loaded successfully!\n")
        
    except Exception as e:
        print(f"Error loading SAM3 video predictor: {e}")
        import traceback
        traceback.print_exc()
        return False
    
    # Start video session
    print("Starting video session...")
    try:
        response = video_predictor.handle_request(
            request=dict(
                type="start_session",
                resource_path=video_path,
            )
        )
        session_id = response["session_id"]
        print(f"✓ Session started: {session_id}\n")
    except Exception as e:
        print(f"Error starting session: {e}")
        import traceback
        traceback.print_exc()
        return False
    
    # Add text prompt
    print(f"Adding text prompt: '{text_prompt}'...")
    try:
        response = video_predictor.handle_request(
            request=dict(
                type="add_prompt",
                session_id=session_id,
                frame_index=0,  # Can use any frame index for text prompts
                text=text_prompt,
            )
        )
        print(f"✓ Text prompt added. Processing video...\n")
    except Exception as e:
        print(f"Error adding prompt: {e}")
        import traceback
        traceback.print_exc()
        return False
    
    # Propagate through video to get outputs for all frames
    print("Propagating through video to get segmentation results...")
    outputs_per_frame = {}
    try:
        for response in video_predictor.handle_stream_request(
            request=dict(
                type="propagate_in_video",
                session_id=session_id,
            )
        ):
            frame_idx = response["frame_index"]
            outputs_per_frame[frame_idx] = response["outputs"]
            if len(outputs_per_frame) % 10 == 0:
                print(f"  Processed {len(outputs_per_frame)} frames...", end='\r')
        print(f"\n✓ Processed {len(outputs_per_frame)} frames with SAM3\n")
    except Exception as e:
        print(f"Error propagating through video: {e}")
        import traceback
        traceback.print_exc()
        return False
    
    # Open input video to get properties
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"Error: Could not open video: {video_path}")
        return False
    
    fps = int(cap.get(cv2.CAP_PROP_FPS)) or 15
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or 640
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or 480
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or len(outputs_per_frame)
    
    print(f"Video properties: {width}x{height} @ {fps}fps, {total_frames} frames\n")
    
    # Resize output to match video if needed (reduce quality for stability)
    if width > 640 or height > 480:
        print(f"Reducing output resolution from {width}x{height} to 640x480 for stability...")
        scale = min(640/width, 480/height)
        width = int(width * scale)
        height = int(height * scale)
        print(f"Output resolution: {width}x{height}")
    
    cap.release()
    
    # Create output video writer
    codecs = [
        ('MJPG', cv2.VideoWriter_fourcc(*'MJPG')),  # Most compatible
        ('mp4v', cv2.VideoWriter_fourcc(*'mp4v')),
        ('XVID', cv2.VideoWriter_fourcc(*'XVID')),
    ]
    
    video_writer = None
    output_path_str = str(output_path)
    if output_path_str.endswith('.mp4'):
        output_path_str = output_path_str.replace('.mp4', '.avi')
        output_path = Path(output_path_str)
    
    for codec_name, fourcc in codecs:
        video_writer = cv2.VideoWriter(output_path_str, fourcc, fps, (width, height))
        if video_writer is not None:
            # Test write
            try:
                test_frame = np.zeros((height, width, 3), dtype=np.uint8)
                video_writer.write(test_frame)
                print(f"Output codec: {codec_name}")
                break
            except:
                if video_writer:
                    video_writer.release()
                video_writer = None
    
    if video_writer is None:
        print("Error: Could not create output video writer")
        return False
    
    # Process frames - SAM3 video predictor processes all frames automatically
    # We need to get the outputs for each frame
    print("Processing frames with SAM3...")
    print("Note: SAM3 processes the entire video. Getting results per frame...")
    
    # The outputs from add_prompt contain results, but we need to process the full video
    # For now, let's read the video and apply the masks from the outputs
    cap = cv2.VideoCapture(video_path)
    frame_count = 0
    
    # Limit processing to avoid segfaults - process every Nth frame or limit total
    num_output_frames = len(outputs_per_frame)
    max_frames_to_process = min(150, num_output_frames)  # Limit to 150 frames max
    frame_skip = max(1, num_output_frames // max_frames_to_process) if max_frames_to_process > 0 else 1
    
    print(f"Processing up to {max_frames_to_process} frames (every {frame_skip} frames) to avoid memory issues...")
    
    try:
        # Get outputs for all frames (SAM3 processes the whole video)
        # The outputs structure depends on SAM3's response format
        # For now, we'll process frame by frame
        
        frame_idx = 0
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            frame_count += 1
            h_frame, w_frame = frame.shape[:2]
            
            # Get outputs for this frame from SAM3
            try:
                # Get outputs for this frame (0-indexed)
                frame_outputs = outputs_per_frame.get(frame_idx, {})
                
                # Debug: print output keys for first frame
                if frame_idx == 0 and frame_count == 1:
                    print(f"\nDebug: Frame 0 output keys: {list(frame_outputs.keys())}")
                    if frame_outputs:
                        for key, val in frame_outputs.items():
                            if hasattr(val, 'shape'):
                                print(f"  {key}: shape={val.shape}, dtype={val.dtype}")
                            elif isinstance(val, (list, tuple)):
                                print(f"  {key}: type={type(val)}, len={len(val)}")
                            else:
                                print(f"  {key}: type={type(val)}")
                
                # SAM3 video predictor outputs structure:
                # Based on sam3_video_inference.py, outputs contain:
                # - object_ids: tensor of object IDs
                # - masks: binary masks tensor [N, H, W]
                # - boxes: boxes in xyxy format [N, 4]
                # - scores: confidence scores [N]
                
                # Try different possible keys
                object_ids = None
                masks_data = None
                boxes_data = None
                scores_data = None
                
                # Check for object_ids
                if "object_ids" in frame_outputs:
                    object_ids = frame_outputs["object_ids"]
                    if hasattr(object_ids, 'cpu'):
                        object_ids = object_ids.cpu().numpy()
                    elif hasattr(object_ids, 'numpy'):
                        object_ids = object_ids.numpy()
                
                # Check for masks (could be "masks", "pred_masks", or in a nested structure)
                for mask_key in ["masks", "pred_masks", "binary_masks", "out_binary_masks"]:
                    if mask_key in frame_outputs:
                        masks_data = frame_outputs[mask_key]
                        break
                
                # If masks_data is a tensor, convert to numpy
                if masks_data is not None:
                    if hasattr(masks_data, 'cpu'):
                        masks_data = masks_data.cpu().numpy()
                    elif hasattr(masks_data, 'numpy'):
                        masks_data = masks_data.numpy()
                    elif not isinstance(masks_data, np.ndarray):
                        masks_data = np.array(masks_data)
                
                # Check for boxes
                for box_key in ["boxes", "pred_boxes", "out_boxes_xyxy", "boxes_xyxy"]:
                    if box_key in frame_outputs:
                        boxes_data = frame_outputs[box_key]
                        break
                
                if boxes_data is not None:
                    if hasattr(boxes_data, 'cpu'):
                        boxes_data = boxes_data.cpu().numpy()
                    elif hasattr(boxes_data, 'numpy'):
                        boxes_data = boxes_data.numpy()
                    elif not isinstance(boxes_data, np.ndarray):
                        boxes_data = np.array(boxes_data)
                
                # Check for scores
                for score_key in ["scores", "pred_scores", "out_probs", "probs"]:
                    if score_key in frame_outputs:
                        scores_data = frame_outputs[score_key]
                        break
                
                if scores_data is not None:
                    if hasattr(scores_data, 'cpu'):
                        scores_data = scores_data.cpu().numpy()
                    elif hasattr(scores_data, 'numpy'):
                        scores_data = scores_data.numpy()
                    elif not isinstance(scores_data, np.ndarray):
                        scores_data = np.array(scores_data)
                
                # If we still don't have masks, check if output is a dict with nested structure
                if masks_data is None and isinstance(frame_outputs, dict):
                    # Try to find any tensor that looks like masks
                    for key, val in frame_outputs.items():
                        if hasattr(val, 'shape') and len(val.shape) >= 2:
                            # Could be masks
                            if val.shape[-2:] == (h_frame, w_frame) or len(val.shape) == 3:
                                masks_data = val
                                if hasattr(masks_data, 'cpu'):
                                    masks_data = masks_data.cpu().numpy()
                                print(f"Found potential masks in key '{key}' with shape {masks_data.shape}")
                                break
                
                # Convert to lists/arrays for processing
                if masks_data is None:
                    masks_data = []
                elif isinstance(masks_data, np.ndarray):
                    if len(masks_data.shape) == 2:
                        # Single mask, make it a list
                        masks_data = [masks_data]
                    elif len(masks_data.shape) == 3:
                        # Multiple masks [N, H, W]
                        masks_data = [masks_data[i] for i in range(masks_data.shape[0])]
                
                if boxes_data is None:
                    boxes_data = []
                elif isinstance(boxes_data, np.ndarray):
                    if len(boxes_data.shape) == 1 and len(boxes_data) == 4:
                        # Single box
                        boxes_data = [boxes_data]
                    elif len(boxes_data.shape) == 2:
                        # Multiple boxes [N, 4]
                        boxes_data = [boxes_data[i] for i in range(boxes_data.shape[0])]
                
                if scores_data is None:
                    scores_data = []
                elif isinstance(scores_data, np.ndarray):
                    if scores_data.shape == ():
                        scores_data = [float(scores_data)]
                    else:
                        scores_data = scores_data.tolist()
                
                # Limit number of objects to process (avoid memory issues)
                max_objects = 10
                if len(masks_data) > max_objects:
                    masks_data = masks_data[:max_objects]
                    boxes_data = boxes_data[:max_objects] if len(boxes_data) > max_objects else boxes_data
                    scores_data = scores_data[:max_objects] if len(scores_data) > max_objects else scores_data
                
                # Debug output for first frame
                if frame_idx == 0 and frame_count == 1:
                    print(f"Debug: Found {len(masks_data)} masks, {len(boxes_data)} boxes, {len(scores_data)} scores")
                
                # Make a copy of frame for annotation
                try:
                    annotated_frame = frame.copy()
                except Exception as e:
                    print(f"Error copying frame: {e}")
                    annotated_frame = frame
                
                # Draw masks and boxes
                if len(masks_data) > 0 and len(boxes_data) > 0:
                    # Ensure we have matching lengths
                    min_len = min(len(masks_data), len(boxes_data), len(scores_data) if len(scores_data) > 0 else len(masks_data))
                    
                    for i in range(min_len):
                        try:
                            mask = masks_data[i]
                            box = boxes_data[i] if i < len(boxes_data) else None
                            score = scores_data[i] if i < len(scores_data) else 0.5
                            
                            # Convert mask to numpy if needed
                            if hasattr(mask, 'cpu'):
                                mask_np = mask.cpu().numpy()
                            else:
                                mask_np = np.array(mask)
                            
                            # Ensure 2D
                            while len(mask_np.shape) > 2:
                                mask_np = mask_np.squeeze()
                            
                            if len(mask_np.shape) != 2:
                                continue
                            
                            mask_h, mask_w = mask_np.shape[:2]
                            
                            # Resize if needed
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
                            
                            # Get color
                            color_name, bgr_color = get_color_name_from_mask(frame, mask_resized)
                            
                            # Draw mask overlay
                            colored_mask = np.zeros_like(annotated_frame)
                            colored_mask[mask_resized] = bgr_color
                            annotated_frame = cv2.addWeighted(annotated_frame, 0.6, colored_mask, 0.4, 0)
                            
                            # Draw contour
                            contours, _ = cv2.findContours(
                                mask_resized.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
                            )
                            cv2.drawContours(annotated_frame, contours, -1, bgr_color, 2)
                            
                            # Draw box and label if available
                            if box is not None:
                                if hasattr(box, 'cpu'):
                                    box_np = box.cpu().numpy()
                                else:
                                    box_np = np.array(box)
                                
                                if len(box_np) >= 4:
                                    # Box format depends on SAM3 output - try different formats
                                    if len(box_np.shape) == 1:
                                        x1, y1, x2, y2 = box_np[:4]
                                    else:
                                        x1, y1, x2, y2 = box_np[0, :4] if box_np.shape[0] > 0 else [0, 0, 0, 0]
                                    
                                    x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)
                                    
                                    cv2.rectangle(annotated_frame, (x1, y1), (x2, y2), bgr_color, 2)
                                    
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
                            # Skip this mask if there's an error
                            if frame_count <= 3:  # Only print first few errors
                                print(f"Warning: Error processing mask {i}: {e}")
                            continue
                
                frame = annotated_frame
                
            except Exception as e:
                # If processing fails, use original frame
                print(f"Warning: Error processing frame {frame_count}: {e}")
            
            # Write frame (ensure it's the right size and type)
            try:
                if annotated_frame.shape[:2] != (height, width):
                    annotated_frame = cv2.resize(annotated_frame, (width, height))
                
                # Ensure frame is uint8 and contiguous
                if annotated_frame.dtype != np.uint8:
                    annotated_frame = annotated_frame.astype(np.uint8)
                if not annotated_frame.flags['C_CONTIGUOUS']:
                    annotated_frame = np.ascontiguousarray(annotated_frame)
                
                video_writer.write(annotated_frame)
            except Exception as e:
                print(f"\nError writing frame {frame_count}: {e}")
                # Try writing original frame as fallback
                try:
                    if frame.shape[:2] != (height, width):
                        frame = cv2.resize(frame, (width, height))
                    video_writer.write(frame)
                except:
                    pass
            
            # Show progress (less frequently to reduce overhead)
            progress = (frame_count / max_frames_to_process) * 100
            if frame_count % 5 == 0:
                print(f"🔬 Processing: {frame_count}/{max_frames_to_process} frames ({progress:.1f}%)", end='\r')
            
            # Skip preview window to reduce memory usage and avoid segfaults
            # Uncomment below if you want preview (may cause segfaults)
            # if frame_count % 10 == 0:
            #     try:
            #         cv2.imshow("🔬 PROCESSING", annotated_frame)
            #         if cv2.waitKey(1) & 0xFF == ord('q'):
            #             print("\nProcessing stopped early by user")
            #             break
            #     except:
            #         pass
            
            frame_idx += 1
            
            # Safety limit
            if frame_count >= max_frames_to_process:
                print(f"\nReached frame limit ({max_frames_to_process}), stopping...")
                break
    
    finally:
        cap.release()
        video_writer.release()
        cv2.destroyAllWindows()
    
    print(f"\n{'='*60}")
    print(f"✓ PROCESSING COMPLETE")
    print(f"{'='*60}")
    print(f"Frames processed: {frame_count}")
    print(f"Output saved to: {output_path}")
    print(f"{'='*60}\n")
    
    return True


def main():
    if not SAM3_AVAILABLE:
        print("Error: SAM3 is not installed.")
        print("Please install SAM3: cd sam3 && pip install -e .")
        return
    
    import sys
    import argparse
    
    # Parse command line arguments
    parser = argparse.ArgumentParser(description="SAM3 Video Processing - Record and process video with text prompts")
    parser.add_argument(
        "--prompt", "-p",
        type=str,
        default=None,
        help="Text prompt for segmentation (e.g., 'person', 'red t-shirt')"
    )
    parser.add_argument(
        "--duration", "-d",
        type=int,
        default=10,
        help="Recording duration in seconds (default: 10)"
    )
    parser.add_argument(
        "--camera", "-c",
        type=int,
        default=0,
        help="Camera index (default: 0)"
    )
    
    args = parser.parse_args()
    
    print("\n" + "="*60)
    print("SAM3 Video Processing")
    print("="*60)
    print(f"\nThis script will:")
    print(f"  1. Record {args.duration} seconds of video from camera {args.camera}")
    print(f"  2. Process it with SAM3 using your text prompt")
    print(f"  3. Save the processed video")
    print("="*60 + "\n")
    
    # Get text prompt from command line, environment, or prompt user
    text_prompt = args.prompt or os.environ.get("FILTER_TEXT", "").strip()
    
    is_interactive = sys.stdin.isatty()
    
    if not text_prompt:
        if is_interactive:
            print("Enter a text description to segment objects.")
            print("Examples: 'person', 'red t-shirt', 'shoe', 'car'")
            text_prompt = input("\nEnter text prompt: ").strip()
        else:
            # Non-interactive mode (from GUI) - use default
            text_prompt = "person"
            print(f"No text prompt provided, using default: '{text_prompt}'")
            print("(Tip: Use --prompt 'your text' or set FILTER_TEXT environment variable)")
    
    if not text_prompt:
        print("Error: Text prompt is required")
        print("Usage: python detect_sam3_video.py --prompt 'person'")
        return
    
    print(f"\nUsing text prompt: '{text_prompt}'")
    print(f"Recording duration: {args.duration} seconds")
    print(f"Camera index: {args.camera}\n")
    
    # Create output directory
    output_dir = Path("recordings")
    output_dir.mkdir(exist_ok=True)
    
    # Generate filenames (use AVI for better compatibility - avoids codec issues)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    raw_video_path = output_dir / f"sam3_raw_{timestamp}.avi"
    processed_video_path = output_dir / f"sam3_processed_{timestamp}_{text_prompt.replace(' ', '_')}.avi"
    
    # Step 1: Record video
    camera_index = args.camera
    duration = args.duration
    
    # Try using ffmpeg directly first (much more stable than OpenCV)
    print("Attempting to record with ffmpeg (more stable)...")
    import subprocess
    
    # Get camera device path
    camera_device = f"/dev/video{camera_index}"
    
    # Try ffmpeg first (reduced quality for stability)
    ffmpeg_cmd = [
        'ffmpeg',
        '-f', 'v4l2',
        '-input_format', 'mjpeg',
        '-video_size', '640x480',  # Reduced resolution for stability
        '-framerate', '15',  # Reduced framerate for stability
        '-i', camera_device,
        '-t', str(duration),
        '-c:v', 'libx264',
        '-preset', 'ultrafast',
        '-crf', '28',  # Lower quality (higher number) for smaller files
        '-pix_fmt', 'yuv420p',
        '-y',
        str(raw_video_path)
    ]
    
    ffmpeg_success = False
    try:
        print(f"Recording with ffmpeg from {camera_device}...")
        result = subprocess.run(
            ffmpeg_cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            timeout=duration + 10  # Add 10 seconds buffer
        )
        
        if result.returncode == 0:
            print("✓ Recording complete with ffmpeg")
            ffmpeg_success = True
        else:
            print(f"ffmpeg failed (code {result.returncode}), trying OpenCV fallback...")
            print(f"Error: {result.stderr.decode()[:200]}")
            
    except FileNotFoundError:
        print("ffmpeg not found, using OpenCV fallback...")
    except subprocess.TimeoutExpired:
        print("ffmpeg timed out, using OpenCV fallback...")
    except Exception as e:
        print(f"ffmpeg error: {e}, using OpenCV fallback...")
    
    # OpenCV fallback if ffmpeg failed
    if not ffmpeg_success:
        try:
            # Try different backends to avoid segfaults
            backends = [
                (cv2.CAP_V4L2, "V4L2"),
                (cv2.CAP_ANY, "ANY"),
            ]
            
            cap = None
            for backend_id, backend_name in backends:
                try:
                    print(f"Trying camera backend: {backend_name}...")
                    cap = cv2.VideoCapture(camera_index, backend_id)
                    
                    if cap.isOpened():
                        # Test read to make sure it works
                        ret, test_frame = cap.read()
                        if ret and test_frame is not None:
                            print(f"✓ Camera opened successfully with {backend_name} backend")
                            break
                        else:
                            cap.release()
                            cap = None
                    else:
                        if cap:
                            cap.release()
                        cap = None
                except Exception as e:
                    print(f"Backend {backend_name} failed: {e}")
                    if cap:
                        try:
                            cap.release()
                        except:
                            pass
                    cap = None
                    continue
            
            if cap is None or not cap.isOpened():
                print(f"Error: Could not open camera at index {camera_index} with any backend")
                return
            
            # Get video quality settings from environment (with defaults)
            video_width = int(os.environ.get("VIDEO_WIDTH", "1280"))
            video_height = int(os.environ.get("VIDEO_HEIGHT", "720"))
            video_fps = int(os.environ.get("VIDEO_FPS", "30"))
            
            print(f"Video settings: {video_width}x{video_height} @ {video_fps} FPS")
            
            # Try to set properties (may fail on some cameras, that's OK)
            try:
                cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
            except:
                pass
            try:
                cap.set(cv2.CAP_PROP_FRAME_WIDTH, video_width)
                cap.set(cv2.CAP_PROP_FRAME_HEIGHT, video_height)
            except:
                pass
            try:
                cap.set(cv2.CAP_PROP_FPS, video_fps)
            except:
                pass
            
            if not record_video(cap, str(raw_video_path), duration_seconds=duration, camera_index=camera_index):
                cap.release()
                return
            
            cap.release()
        except Exception as e:
            print(f"Error with OpenCV fallback: {e}")
            import traceback
            traceback.print_exc()
            return
    
    # Step 2: Process video
    if not process_video_with_sam3(str(raw_video_path), text_prompt, str(processed_video_path)):
        return
    
    print(f"{'='*60}")
    print(f"✅ STAGE 3: COMPLETE")
    print(f"{'='*60}")
    print(f"All processing finished successfully!")
    print(f"\n📁 Output files:")
    print(f"  Raw video: {raw_video_path}")
    print(f"  Processed video: {processed_video_path}")
    print(f"\n💡 You can now:")
    print(f"  - View the processed video: {processed_video_path}")
    print(f"  - Run again with a different text prompt")
    print(f"{'='*60}\n")


if __name__ == "__main__":
    main()

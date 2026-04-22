"""
SAM3 Video Processing GUI
A simple GUI to record video, enter text prompt, and process with SAM3.
"""

import tkinter as tk
from tkinter import ttk, messagebox, filedialog
import cv2
import numpy as np
from pathlib import Path
from datetime import datetime
import subprocess
import threading
import os
import sys

# Try to import SAM3 (lazy import to avoid segfaults)
SAM3_AVAILABLE = None
build_sam3_video_predictor = None

def check_sam3_available():
    """Check if SAM3 is available (lazy import)."""
    global SAM3_AVAILABLE, build_sam3_video_predictor
    if SAM3_AVAILABLE is None:
        try:
            from sam3.model_builder import build_sam3_video_predictor
            SAM3_AVAILABLE = True
        except ImportError:
            SAM3_AVAILABLE = False
            build_sam3_video_predictor = None
    return SAM3_AVAILABLE


class SAM3VideoGUI:
    def __init__(self, root):
        self.root = root
        self.root.title("SAM3 Video Processing")
        self.root.geometry("800x700")
        
        self.raw_video_path = None
        self.processed_video_path = None
        self.is_recording = False
        self.cap = None
        self.video_predictor = None
        
        self.setup_ui()
        
    def setup_ui(self):
        # Main container
        main_frame = ttk.Frame(self.root, padding="10")
        main_frame.grid(row=0, column=0, sticky=(tk.W, tk.E, tk.N, tk.S))
        self.root.columnconfigure(0, weight=1)
        self.root.rowconfigure(0, weight=1)
        
        # Title
        title_label = ttk.Label(main_frame, text="SAM3 Video Processing", 
                               font=('Arial', 16, 'bold'))
        title_label.grid(row=0, column=0, columnspan=2, pady=(0, 20))
        
        # ========== SECTION 1: Video Recording ==========
        record_frame = ttk.LabelFrame(main_frame, text="1. Record Video", padding="10")
        record_frame.grid(row=1, column=0, columnspan=2, sticky=(tk.W, tk.E), pady=10)
        
        # Camera index
        ttk.Label(record_frame, text="Camera Index:").grid(row=0, column=0, sticky=tk.W, padx=5)
        self.camera_var = tk.StringVar(value="0")
        camera_entry = ttk.Entry(record_frame, textvariable=self.camera_var, width=10)
        camera_entry.grid(row=0, column=1, sticky=tk.W, padx=5)
        
        # Duration
        ttk.Label(record_frame, text="Duration (seconds):").grid(row=0, column=2, sticky=tk.W, padx=5)
        self.duration_var = tk.StringVar(value="10")
        duration_entry = ttk.Entry(record_frame, textvariable=self.duration_var, width=10)
        duration_entry.grid(row=0, column=3, sticky=tk.W, padx=5)
        
        # Record button
        self.record_btn = ttk.Button(record_frame, text="📹 Start Recording", 
                                     command=self.start_recording)
        self.record_btn.grid(row=1, column=0, columnspan=4, pady=10)
        
        # Status label for recording
        self.record_status = ttk.Label(record_frame, text="Ready to record", 
                                       foreground="gray")
        self.record_status.grid(row=2, column=0, columnspan=4, pady=5)
        
        # Video path display
        self.video_path_label = ttk.Label(record_frame, text="No video recorded", 
                                          foreground="gray", wraplength=600)
        self.video_path_label.grid(row=3, column=0, columnspan=4, pady=5)
        
        # ========== SECTION 2: Text Prompt ==========
        prompt_frame = ttk.LabelFrame(main_frame, text="2. Enter Text Prompt", padding="10")
        prompt_frame.grid(row=2, column=0, columnspan=2, sticky=(tk.W, tk.E), pady=10)
        
        ttk.Label(prompt_frame, text="What to segment:").grid(row=0, column=0, sticky=tk.W, padx=5)
        self.prompt_var = tk.StringVar(value="person")
        prompt_entry = ttk.Entry(prompt_frame, textvariable=self.prompt_var, width=50)
        prompt_entry.grid(row=0, column=1, sticky=(tk.W, tk.E), padx=5, pady=5)
        prompt_frame.columnconfigure(1, weight=1)
        
        # Examples
        examples_label = ttk.Label(prompt_frame, 
                                  text="Examples: 'person', 'red t-shirt', 'shoe', 'car'",
                                  foreground="gray", font=('Arial', 9))
        examples_label.grid(row=1, column=0, columnspan=2, sticky=tk.W, padx=5)
        
        # ========== SECTION 3: Process Video ==========
        process_frame = ttk.LabelFrame(main_frame, text="3. Process Video", padding="10")
        process_frame.grid(row=3, column=0, columnspan=2, sticky=(tk.W, tk.E), pady=10)
        
        # Process button
        self.process_btn = ttk.Button(process_frame, text="🔬 Process with SAM3", 
                                      command=self.process_video,
                                      state="disabled")
        self.process_btn.grid(row=0, column=0, pady=10)
        
        # Status label for processing
        self.process_status = ttk.Label(process_frame, text="Record a video first", 
                                        foreground="gray")
        self.process_status.grid(row=1, column=0, pady=5)
        
        # Progress bar
        self.progress = ttk.Progressbar(process_frame, mode='indeterminate')
        self.progress.grid(row=2, column=0, sticky=(tk.W, tk.E), pady=5)
        process_frame.columnconfigure(0, weight=1)
        
        # ========== SECTION 4: Results ==========
        results_frame = ttk.LabelFrame(main_frame, text="4. Results", padding="10")
        results_frame.grid(row=4, column=0, columnspan=2, sticky=(tk.W, tk.E), pady=10)
        
        # Output path
        self.output_path_label = ttk.Label(results_frame, text="No processed video yet", 
                                           foreground="gray", wraplength=600)
        self.output_path_label.grid(row=0, column=0, pady=5)
        
        # View button
        self.view_btn = ttk.Button(results_frame, text="🎬 View Processed Video", 
                                  command=self.view_video,
                                  state="disabled")
        self.view_btn.grid(row=1, column=0, pady=5)
        
        # Configure main frame
        main_frame.columnconfigure(0, weight=1)
        
    def start_recording(self):
        """Start recording video in a separate thread."""
        if self.is_recording:
            messagebox.showwarning("Already Recording", "Recording is already in progress!")
            return
        
        try:
            camera_index = int(self.camera_var.get())
            duration = int(self.duration_var.get())
        except ValueError:
            messagebox.showerror("Invalid Input", "Please enter valid numbers for camera index and duration.")
            return
        
        if duration <= 0 or duration > 60:
            messagebox.showerror("Invalid Duration", "Duration must be between 1 and 60 seconds.")
            return
        
        # Disable button during recording
        self.record_btn.config(state="disabled")
        self.record_status.config(text="Recording...", foreground="orange")
        
        # Start recording in thread
        thread = threading.Thread(target=self.record_video_thread, 
                                  args=(camera_index, duration), daemon=True)
        thread.start()
        
    def record_video_thread(self, camera_index, duration):
        """Record video in background thread."""
        try:
            # Create output directory
            output_dir = Path("recordings")
            output_dir.mkdir(exist_ok=True)
            
            # Generate filename
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            video_path = output_dir / f"sam3_raw_{timestamp}.avi"
            
            self.is_recording = True
            
            # Use OpenCV directly like the other working scripts
            # Open camera (same approach as detect_basic.py)
            cap = cv2.VideoCapture(camera_index)
            
            if not cap.isOpened():
                self.root.after(0, self.recording_complete, False, f"Could not open camera {camera_index}")
                return
            
            # Set camera properties (same as other scripts)
            try:
                cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
                cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
                cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
                cap.set(cv2.CAP_PROP_FPS, 15)
            except:
                pass
            
            # Get actual properties
            width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or 640
            height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or 480
            fps = int(cap.get(cv2.CAP_PROP_FPS)) or 15
            
            # Read a test frame to get actual dimensions
            ret, test_frame = cap.read()
            if ret and test_frame is not None:
                actual_height, actual_width = test_frame.shape[:2]
                width, height = actual_width, actual_height
            
            # Create temporary directory for frames
            import tempfile
            temp_dir = tempfile.mkdtemp(prefix="sam3_frames_")
            
            start_time = cv2.getTickCount()
            frame_count = 0
            
            try:
                # Recording loop with preview (same approach as detect_basic.py)
                while True:
                    ret, frame = cap.read()
                    if not ret:
                        break
                    
                    # Resize if needed
                    if frame.shape[:2] != (height, width):
                        frame = cv2.resize(frame, (width, height))
                    
                    # Calculate elapsed time
                    elapsed = (cv2.getTickCount() - start_time) / cv2.getTickFrequency()
                    remaining = duration - elapsed
                    
                    if remaining <= 0:
                        break
                    
                    # Save frame as image
                    try:
                        from PIL import Image
                        frame_file = os.path.join(temp_dir, f"frame_{frame_count:06d}.jpg")
                        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                        frame_pil = Image.fromarray(frame_rgb)
                        frame_pil.save(frame_file, quality=95, optimize=False)
                        frame_count += 1
                    except Exception as e:
                        print(f"Warning: Error saving frame: {e}")
                    
                    # Show preview with recording indicator
                    preview_frame = frame.copy()
                    
                    # Add red recording indicator
                    cv2.circle(preview_frame, (30, 30), 10, (0, 0, 255), -1)
                    cv2.circle(preview_frame, (30, 30), 12, (255, 255, 255), 2)
                    
                    # Add recording text
                    progress_text = f"RECORDING: {elapsed:.1f}s / {duration}s"
                    (text_w, text_h), _ = cv2.getTextSize(progress_text, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)
                    cv2.rectangle(preview_frame, (50, 10), (50 + text_w + 10, 10 + text_h + 10), (0, 0, 0), -1)
                    cv2.putText(preview_frame, progress_text, (55, 30),
                               cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2, cv2.LINE_AA)
                    
                    cv2.putText(preview_frame, "Press 'q' to stop", (10, height - 10),
                               cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2, cv2.LINE_AA)
                    
                    # Show preview
                    cv2.imshow("Recording - Press 'q' to stop", preview_frame)
                    key = cv2.waitKey(1) & 0xFF
                    if key == ord('q'):
                        print("Recording stopped early by user")
                        break
                
                # Combine frames into video using ffmpeg (after loop ends)
                if frame_count > 0:
                    self.root.after(0, self.update_record_status, "Combining frames into video...")
                    
                    ffmpeg_cmd = [
                        'ffmpeg',
                        '-y',
                        '-framerate', str(fps),
                        '-i', os.path.join(temp_dir, 'frame_%06d.jpg'),
                        '-c:v', 'libx264',
                        '-preset', 'ultrafast',
                        '-crf', '28',
                        '-pix_fmt', 'yuv420p',
                        str(video_path)
                    ]
                    
                    try:
                        result = subprocess.run(
                            ffmpeg_cmd,
                            stdout=subprocess.PIPE,
                            stderr=subprocess.PIPE,
                            timeout=duration + 10
                        )
                        
                        if result.returncode == 0:
                            self.raw_video_path = str(video_path)
                            self.root.after(0, self.recording_complete, True, str(video_path))
                        else:
                            error_msg = result.stderr.decode()[:200]
                            self.root.after(0, self.recording_complete, False, error_msg)
                    except FileNotFoundError:
                        self.root.after(0, self.recording_complete, False, "ffmpeg not found. Please install ffmpeg.")
                    except Exception as e:
                        self.root.after(0, self.recording_complete, False, str(e))
                else:
                    self.root.after(0, self.recording_complete, False, "No frames captured")
                
                # Clean up
                try:
                    import shutil
                    shutil.rmtree(temp_dir)
                except:
                    pass
                        
            except Exception as e:
                print(f"Recording error: {e}")
                import traceback
                traceback.print_exc()
                self.root.after(0, self.recording_complete, False, str(e))
            finally:
                cap.release()
                cv2.destroyAllWindows()
                
        except Exception as e:
            self.root.after(0, self.recording_complete, False, str(e))
        finally:
            self.is_recording = False
    
    def update_record_status(self, message):
        """Update recording status from thread."""
        self.record_status.config(text=message, foreground="orange")
    
    def recording_complete(self, success, message):
        """Update UI after recording completes."""
        self.record_btn.config(state="normal")
        
        if success:
            self.record_status.config(text="✓ Recording complete!", foreground="green")
            self.video_path_label.config(text=f"Video saved: {message}", foreground="black")
            self.process_btn.config(state="normal")
            self.process_status.config(text="Ready to process", foreground="gray")
        else:
            self.record_status.config(text=f"✗ Recording failed: {message}", foreground="red")
            self.video_path_label.config(text="Recording failed", foreground="red")
    
    def process_video(self):
        """Process video with SAM3."""
        if not self.raw_video_path or not os.path.exists(self.raw_video_path):
            messagebox.showerror("No Video", "Please record a video first!")
            return
        
        text_prompt = self.prompt_var.get().strip()
        if not text_prompt:
            messagebox.showerror("No Prompt", "Please enter a text prompt!")
            return
        
        if not check_sam3_available():
            messagebox.showerror("SAM3 Not Available", 
                                "SAM3 is not installed. Please install it first.")
            return
        
        # Disable button and show progress
        self.process_btn.config(state="disabled")
        self.process_status.config(text="Processing with SAM3...", foreground="orange")
        self.progress.start()
        
        # Process in thread
        thread = threading.Thread(target=self.process_video_thread, 
                                  args=(text_prompt,), daemon=True)
        thread.start()
    
    def process_video_thread(self, text_prompt):
        """Process video in background thread."""
        global build_sam3_video_predictor
        
        # Track current session ID for cleanup
        current_session_id = None
        
        try:
            # Generate output path
            output_dir = Path("recordings")
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            processed_path = output_dir / f"sam3_processed_{timestamp}_{text_prompt.replace(' ', '_')}.avi"
            
            # Clean up any previous session before starting new one
            if self.video_predictor is not None:
                self.root.after(0, self.update_status, "Cleaning up previous session...")
                try:
                    # Close any existing sessions
                    # Get all active sessions (if we can access them)
                    import gc
                    gc.collect()
                    
                    # Clear CUDA cache
                    try:
                        import torch
                        if torch.cuda.is_available():
                            torch.cuda.empty_cache()
                    except:
                        pass
                except Exception as e:
                    print(f"Warning during cleanup: {e}")
            
            # Load SAM3 model (first time only)
            if self.video_predictor is None:
                self.root.after(0, self.update_status, "Loading SAM3 model...")
                
                project_root = Path(__file__).parent
                bpe_path = project_root / "sam3" / "sam3" / "assets" / "bpe_simple_vocab_16e6.txt.gz"
                
                if not bpe_path.exists():
                    bpe_path = project_root / "sam3" / "assets" / "bpe_simple_vocab_16e6.txt.gz"
                
                # Import build function if not already imported
                if build_sam3_video_predictor is None:
                    from sam3.model_builder import build_sam3_video_predictor
                
                if bpe_path.exists():
                    self.video_predictor = build_sam3_video_predictor(bpe_path=str(bpe_path))
                else:
                    self.video_predictor = build_sam3_video_predictor()
            
            # Start session
            self.root.after(0, self.update_status, "Starting video session...")
            response = self.video_predictor.handle_request(
                request=dict(
                    type="start_session",
                    resource_path=self.raw_video_path,
                )
            )
            current_session_id = response["session_id"]
            
            # Add text prompt
            self.root.after(0, self.update_status, "Adding text prompt...")
            response = self.video_predictor.handle_request(
                request=dict(
                    type="add_prompt",
                    session_id=current_session_id,
                    frame_index=0,
                    text=text_prompt,
                )
            )
            
            # Propagate through video
            self.root.after(0, self.update_status, "Processing video frames...")
            outputs_per_frame = {}
            total_frames = 0
            for response in self.video_predictor.handle_stream_request(
                request=dict(
                    type="propagate_in_video",
                    session_id=current_session_id,
                )
            ):
                frame_idx = response["frame_index"]
                outputs_per_frame[frame_idx] = response["outputs"]
                total_frames = len(outputs_per_frame)
                if total_frames % 10 == 0:
                    self.root.after(0, self.update_status, 
                                   f"Processing... {total_frames} frames")
            
            # Now apply masks to video and save
            self.root.after(0, self.update_status, "Applying masks to video...")
            success = self.apply_masks_to_video(self.raw_video_path, outputs_per_frame, 
                                               text_prompt, str(processed_path))
            
            # Clean up session after processing
            if current_session_id is not None:
                try:
                    self.video_predictor.handle_request(
                        request=dict(
                            type="close_session",
                            session_id=current_session_id,
                        )
                    )
                except:
                    pass
            
            # Clear CUDA cache after processing
            try:
                import torch
                import gc
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                gc.collect()
            except:
                pass
            
            if success:
                self.processed_video_path = str(processed_path)
                self.root.after(0, self.processing_complete, True, str(processed_path))
            else:
                self.root.after(0, self.processing_complete, False, "Failed to apply masks")
                
        except Exception as e:
            import traceback
            error_msg = f"{str(e)}\n{traceback.format_exc()}"
            
            # Clean up session on error too
            if 'current_session_id' in locals() and current_session_id is not None:
                try:
                    self.video_predictor.handle_request(
                        request=dict(
                            type="close_session",
                            session_id=current_session_id,
                        )
                    )
                except:
                    pass
            
            # Clear CUDA cache on error
            try:
                import torch
                import gc
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                gc.collect()
            except:
                pass
            
            self.root.after(0, self.processing_complete, False, error_msg)
    
    def update_status(self, message):
        """Update status label from thread."""
        self.process_status.config(text=message, foreground="orange")
    
    def apply_masks_to_video(self, video_path, outputs_per_frame, text_prompt, output_path):
        """Apply SAM3 masks to video frames and save."""
        try:
            cap = cv2.VideoCapture(video_path)
            if not cap.isOpened():
                return False
            
            fps = int(cap.get(cv2.CAP_PROP_FPS)) or 15
            width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or 640
            height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or 480
            
            # Create video writer
            fourcc = cv2.VideoWriter_fourcc(*'MJPG')
            video_writer = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
            
            if video_writer is None:
                cap.release()
                return False
            
            frame_idx = 0
            frame_count = 0
            debug_printed = False
            
            while True:
                ret, frame = cap.read()
                if not ret:
                    break
                
                # Get outputs for this frame
                frame_outputs = outputs_per_frame.get(frame_idx, {})
                
                # Debug: print structure for first frame
                if not debug_printed and frame_outputs:
                    print(f"\n=== Debug: Frame {frame_idx} output structure ===")
                    print(f"Keys: {list(frame_outputs.keys())}")
                    for key, val in frame_outputs.items():
                        if hasattr(val, 'shape'):
                            print(f"  {key}: shape={val.shape}, dtype={val.dtype}, type={type(val)}")
                        elif isinstance(val, (list, tuple)):
                            print(f"  {key}: type={type(val)}, len={len(val)}")
                            if len(val) > 0 and hasattr(val[0], 'shape'):
                                print(f"    First element shape: {val[0].shape}")
                        else:
                            print(f"  {key}: type={type(val)}")
                    debug_printed = True
                
                # Extract masks, boxes, scores - SAM3 uses specific keys
                masks_data = frame_outputs.get("out_binary_masks", None)
                boxes_data = frame_outputs.get("out_boxes_xywh", None)  # Normalized xywh format
                scores_data = frame_outputs.get("out_probs", None)
                object_ids = frame_outputs.get("out_obj_ids", None)
                
                # Convert to numpy if needed (they should already be numpy from SAM3)
                if masks_data is not None and not isinstance(masks_data, np.ndarray):
                    if hasattr(masks_data, 'cpu'):
                        masks_data = masks_data.cpu().numpy()
                    elif hasattr(masks_data, 'numpy'):
                        masks_data = masks_data.numpy()
                    else:
                        masks_data = np.array(masks_data)
                
                if boxes_data is not None and not isinstance(boxes_data, np.ndarray):
                    if hasattr(boxes_data, 'cpu'):
                        boxes_data = boxes_data.cpu().numpy()
                    elif hasattr(boxes_data, 'numpy'):
                        boxes_data = boxes_data.numpy()
                    else:
                        boxes_data = np.array(boxes_data)
                
                if scores_data is not None and not isinstance(scores_data, np.ndarray):
                    if hasattr(scores_data, 'cpu'):
                        scores_data = scores_data.cpu().numpy()
                    elif hasattr(scores_data, 'numpy'):
                        scores_data = scores_data.numpy()
                    else:
                        scores_data = np.array(scores_data)
                
                # Process masks
                annotated_frame = frame.copy()
                
                if masks_data is not None and masks_data.size > 0:
                    # SAM3 outputs: out_binary_masks shape is [N, H, W] where N is number of objects
                    if len(masks_data.shape) == 2:
                        # Single mask [H, W]
                        masks_list = [masks_data]
                    elif len(masks_data.shape) == 3:
                        # Multiple masks [N, H, W]
                        masks_list = [masks_data[i] for i in range(masks_data.shape[0])]
                    else:
                        masks_list = []
                    
                    # Draw each mask
                    for i, mask in enumerate(masks_list[:10]):  # Limit to 10 objects
                        try:
                            # Mask is already boolean from SAM3
                            if mask.dtype != bool:
                                mask = mask.astype(bool)
                            
                            # Get mask dimensions (SAM3 outputs at video resolution)
                            mask_h, mask_w = mask.shape[:2]
                            
                            # Resize mask to match frame if needed
                            if mask_h != height or mask_w != width:
                                mask_resized = cv2.resize(mask.astype(np.uint8), (width, height), 
                                                      interpolation=cv2.INTER_NEAREST).astype(bool)
                            else:
                                mask_resized = mask
                            
                            # Generate color for this mask (consistent per object)
                            np.random.seed(i)
                            color = tuple(int(c) for c in np.random.randint(50, 255, 3))
                            
                            # Draw mask overlay with transparency
                            colored_mask = np.zeros_like(annotated_frame)
                            colored_mask[mask_resized] = color
                            annotated_frame = cv2.addWeighted(annotated_frame, 0.6, colored_mask, 0.4, 0)
                            
                            # Draw contour
                            contours, _ = cv2.findContours(mask_resized.astype(np.uint8), 
                                                          cv2.RETR_EXTERNAL, 
                                                          cv2.CHAIN_APPROX_SIMPLE)
                            if contours:
                                cv2.drawContours(annotated_frame, contours, -1, color, 2)
                            
                            # Draw box if available (convert from normalized xywh to xyxy)
                            if boxes_data is not None and i < len(boxes_data):
                                try:
                                    box_xywh = boxes_data[i]  # Normalized [x, y, w, h] in 0-1 range
                                    
                                    # Convert from normalized xywh to pixel xyxy
                                    x_norm, y_norm, w_norm, h_norm = box_xywh
                                    x1 = int(x_norm * width)
                                    y1 = int(y_norm * height)
                                    x2 = int((x_norm + w_norm) * width)
                                    y2 = int((y_norm + h_norm) * height)
                                    
                                    # Draw rectangle
                                    cv2.rectangle(annotated_frame, (x1, y1), (x2, y2), color, 2)
                                    
                                    # Draw label with score
                                    score = 0.5
                                    if scores_data is not None and i < len(scores_data):
                                        score = float(scores_data[i])
                                    
                                    label = f"{text_prompt} {score:.2f}"
                                    label_size, _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
                                    label_y = max(y1 - 5, label_size[1] + 5)
                                    
                                    # Draw label background
                                    cv2.rectangle(annotated_frame, 
                                                 (x1, label_y - label_size[1] - 5),
                                                 (x1 + label_size[0] + 5, label_y + 5),
                                                 color, -1)
                                    
                                    # Draw label text
                                    text_color = (255, 255, 255) if sum(color) < 400 else (0, 0, 0)
                                    cv2.putText(annotated_frame, label, (x1 + 2, label_y),
                                               cv2.FONT_HERSHEY_SIMPLEX, 0.6, text_color, 2)
                                except Exception as e:
                                    if frame_idx == 0:
                                        print(f"Warning: Error drawing box: {e}")
                        except Exception as e:
                            if frame_idx == 0:
                                print(f"Warning: Error processing mask {i}: {e}")
                
                video_writer.write(annotated_frame)
                frame_idx += 1
                frame_count += 1
            
            cap.release()
            video_writer.release()
            
            if debug_printed:
                print(f"\n=== Processed {frame_count} frames ===")
            
            return True
            
        except Exception as e:
            print(f"Error applying masks: {e}")
            import traceback
            traceback.print_exc()
            return False
    
    def processing_complete(self, success, message):
        """Update UI after processing completes."""
        self.progress.stop()
        self.process_btn.config(state="normal")
        
        if success:
            self.process_status.config(text="✓ Processing complete!", foreground="green")
            self.output_path_label.config(text=f"Processed video: {message}", foreground="black")
            self.view_btn.config(state="normal")
        else:
            self.process_status.config(text=f"✗ Processing failed", foreground="red")
            self.output_path_label.config(text=f"Error: {message[:100]}", foreground="red")
            messagebox.showerror("Processing Failed", f"Error: {message[:500]}")
    
    def view_video(self):
        """Open processed video with default player."""
        if not self.processed_video_path or not os.path.exists(self.processed_video_path):
            messagebox.showerror("No Video", "No processed video available!")
            return
        
        try:
            # Try multiple methods to open video
            if sys.platform == "linux":
                # Try different video players in order of preference
                # cvlc (command-line VLC) avoids Qt plugin issues
                players = [
                    ["cvlc", "--play-and-exit", self.processed_video_path],  # VLC command line (no Qt)
                    ["mpv", self.processed_video_path],  # mpv is usually more reliable
                    ["xdg-open", self.processed_video_path],  # Default app
                ]
                
                opened = False
                for player_cmd in players:
                    try:
                        # Check if command exists
                        which_cmd = ["which", player_cmd[0]]
                        result = subprocess.run(
                            which_cmd,
                            stdout=subprocess.PIPE,
                            stderr=subprocess.PIPE,
                            timeout=1
                        )
                        if result.returncode == 0:
                            # Command exists, try to open
                            subprocess.Popen(player_cmd, 
                                            stdout=subprocess.DEVNULL, 
                                            stderr=subprocess.DEVNULL)
                            opened = True
                            break
                    except (FileNotFoundError, subprocess.TimeoutExpired):
                        continue
                    except Exception:
                        continue
                
                if not opened:
                    # Fallback: show path in message box
                    self.show_video_path()
                    
            elif sys.platform == "darwin":
                subprocess.Popen(["open", self.processed_video_path])
            elif sys.platform == "win32":
                os.startfile(self.processed_video_path)
        except Exception as e:
            # If all methods fail, show the path
            self.show_video_path()
    
    def show_video_path(self):
        """Show video path in a dialog for manual opening."""
        abs_path = os.path.abspath(self.processed_video_path)
        message = f"Video saved at:\n\n{abs_path}\n\n"
        message += "You can open it manually with your preferred video player."
        
        # Create a dialog with copy button
        dialog = tk.Toplevel(self.root)
        dialog.title("Video Location")
        dialog.geometry("600x150")
        
        ttk.Label(dialog, text=message, wraplength=550).pack(pady=10)
        
        # Copy to clipboard button
        def copy_path():
            self.root.clipboard_clear()
            self.root.clipboard_append(abs_path)
            messagebox.showinfo("Copied", "Path copied to clipboard!")
        
        ttk.Button(dialog, text="Copy Path to Clipboard", command=copy_path).pack(pady=5)
        ttk.Button(dialog, text="Close", command=dialog.destroy).pack(pady=5)


def main():
    """Main entry point with error handling."""
    try:
        # Don't check SAM3 at startup - check when needed
        print("Initializing GUI...")
        root = tk.Tk()
        print("Creating application...")
        app = SAM3VideoGUI(root)
        print("Starting main loop...")
        root.mainloop()
    except Exception as e:
        print(f"Error in main: {e}")
        import traceback
        traceback.print_exc()
        import sys
        sys.exit(1)


if __name__ == "__main__":
    main()


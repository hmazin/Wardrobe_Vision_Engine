from ultralytics import YOLO
import cv2
import signal
import sys

# Use the camera index you discovered
CAMERA_INDEX = 0


def cleanup_resources(cap, video_writer, video_path=None):
    """Clean up camera and video writer resources."""
    if cap is not None:
        cap.release()
    if video_writer is not None:
        video_writer.release()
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
    cv2.destroyAllWindows()


def main():
    # Load YOLOv8 model - check for environment variable first (set by GUI launcher)
    import os
    model_path = os.environ.get("YOLO_MODEL_PATH", "yolov8x.pt")
    print(f"Loading model from: {model_path}")
    model = YOLO(model_path)

    # Open the selected camera
    cap = cv2.VideoCapture(CAMERA_INDEX)
    if not cap.isOpened():
        print(f"Error: Could not open camera at index {CAMERA_INDEX}")
        return

    print(f"Using camera index {CAMERA_INDEX}. Press 'q' to quit.")
    
    # Check if recording is enabled
    record_video = os.environ.get("RECORD_VIDEO", "0") == "1"
    video_writer = None
    first_frame = None
    use_first_frame = False
    if record_video:
        video_path = os.environ.get("RECORD_VIDEO_PATH", "output.mp4")
        # Get frame dimensions - try from camera properties first
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        if width == 0 or height == 0:
            # If properties not available, read a test frame
            ret, first_frame = cap.read()
            if not ret:
                print("Error: Could not read frame to determine dimensions")
                record_video = False
            else:
                height, width = first_frame.shape[:2]
                use_first_frame = True
        if record_video:
            fps = 30  # Default FPS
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
            if use_first_frame and first_frame is not None:
                frame = first_frame
                use_first_frame = False
                ret = True
            else:
                ret, frame = cap.read()
            if not ret:
                print("Error: Failed to read frame from camera.")
                break

            # Run YOLO inference on the frame
            # This returns a list of results (one per image); we have only one image.
            results = model(frame, verbose=False)
            result = results[0]

            # Draw bounding boxes and labels on the frame
            annotated_frame = result.plot()
            
            # Write frame to video if recording
            if video_writer is not None and video_writer.isOpened():
                # Ensure frame matches video dimensions
                if annotated_frame.shape[:2] != (height, width):
                    annotated_frame = cv2.resize(annotated_frame, (width, height))
                video_writer.write(annotated_frame)

            # OPTIONAL: print what it sees in the terminal
            # (uncomment if you want text output too)
            #
            # for box in result.boxes:
            #     cls_id = int(box.cls[0])
            #     conf = float(box.conf[0])
            #     name = result.names[cls_id]
            #     print(f"Detected {name} ({conf:.2f})")

            # Show the annotated frame
            window_title = f"YOLOv8 - Camera index {CAMERA_INDEX}"
            if record_video:
                window_title += " [RECORDING]"
            cv2.imshow(window_title, annotated_frame)

            # Press 'q' to quit
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
    except KeyboardInterrupt:
        print("\n\nInterrupted by user...")
    except Exception as e:
        print(f"\n\nError occurred: {e}")
    finally:
        cleanup_resources(cap, video_writer, video_path)


if __name__ == "__main__":
    main()

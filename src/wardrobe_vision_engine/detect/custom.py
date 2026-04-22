from ultralytics import YOLO
import cv2

# Use the camera index you validated with ffplay
CAMERA_INDEX = 0  # or 1 if that's the stable one

def main():
    import os
    model_path = os.environ.get("YOLO_MODEL_PATH", "")
    if not model_path:
        print("Warning: YOLO_MODEL_PATH not set. Please select a model in the GUI or set the environment variable.")
        print("  Example: export YOLO_MODEL_PATH=/path/to/your/best.pt")
        return
    print(f"Loading model from: {model_path}")
    model = YOLO(model_path)

    print(model.names)

    # Get video quality settings from environment (with defaults)
    video_width = int(os.environ.get("VIDEO_WIDTH", "1280"))
    video_height = int(os.environ.get("VIDEO_HEIGHT", "720"))
    video_fps = int(os.environ.get("VIDEO_FPS", "30"))
    
    print(f"Video settings: {video_width}x{video_height} @ {video_fps} FPS")
    
    # Open the selected camera with V4L2 backend
    cap = cv2.VideoCapture(CAMERA_INDEX, cv2.CAP_V4L2)

    # Force MJPEG to avoid YUYV bandwidth/corruption issues
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))

    # Set video quality settings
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

    while True:
        ret, frame = cap.read()
        if not ret:
            print("Error: Failed to read frame from camera.")
            break

        # Run YOLO inference
        results = model(frame, verbose=False)
        result = results[0]

        annotated_frame = result.plot()
        
        # Write frame to video if recording
        if video_writer is not None and video_writer.isOpened():
            # Ensure frame matches video dimensions
            if annotated_frame.shape[:2] != (height, width):
                annotated_frame = cv2.resize(annotated_frame, (width, height))
            video_writer.write(annotated_frame)

        window_title = f"YOLOv8 - Camera index {CAMERA_INDEX}"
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

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    if video_writer is not None:
        video_writer.release()
        print(f"Recording saved to: {video_path}")
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()


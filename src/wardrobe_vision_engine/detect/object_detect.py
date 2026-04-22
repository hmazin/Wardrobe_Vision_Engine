from ultralytics import YOLO
import cv2

# Configuration
CAMERA_INDEX = 0                  # Default camera index (try 0, 1, 2, etc. if this doesn't work)
MODEL_NAME = "yolov8m.pt"         # or yolov8s.pt / yolov8l.pt / yolov8x.pt
CONF_THRESH = 0.25                # 0.2–0.4 common range

# If TARGET_CLASS_NAME is None or "", show ALL classes (default)
# Example values:
#   TARGET_CLASS_NAME = None          -> all classes
#   TARGET_CLASS_NAME = ""            -> all classes
#   TARGET_CLASS_NAME = "person"      -> only person
#   TARGET_CLASS_NAME = "bottle"      -> only bottle
# TARGET_CLASS_NAME = None

TARGET_CLASS_NAME = None  # Default to None (all classes), can be overridden by environment variable
def main():
    # Check for environment variable first (set by GUI launcher), otherwise use default
    import os
    model_name = os.environ.get("YOLO_MODEL_PATH", MODEL_NAME)
    
    # Get target class from environment variable or use default
    target_class = os.environ.get("FILTER_CLASS_NAME", TARGET_CLASS_NAME)
    if target_class == "":
        target_class = None
    
    print(f"Loading model from: {model_name}")
    model = YOLO(model_name)

    # Decide whether we filter by class or not
    class_filter = None
    target_class_id = None
    target_name_for_print = "ALL classes"

    if target_class is not None and target_class != "":
        # Build name -> id mapping
        name_to_id = {name: idx for idx, name in model.names.items()}

        if target_class not in name_to_id:
            print(f"Error: class '{target_class}' not found in model.names")
            print("Available class names include (first 20 shown):")
            for i, (cid, cname) in enumerate(model.names.items()):
                if i >= 20:
                    print("...")
                    break
                print(f"  {cid}: {cname}")
            return

        target_class_id = name_to_id[target_class]
        class_filter = [target_class_id]
        target_name_for_print = f"ONLY '{target_class}' (id={target_class_id})"

    # Open camera - try multiple indices if needed
    camera_index = int(os.environ.get("CAMERA_INDEX", str(CAMERA_INDEX)))
    cap = None
    working_index = None
    
    # Try camera indices starting from the specified one, then try 0, 1, 2
    # Get video quality settings from environment (with defaults)
    video_width = int(os.environ.get("VIDEO_WIDTH", "1280"))
    video_height = int(os.environ.get("VIDEO_HEIGHT", "720"))
    video_fps = int(os.environ.get("VIDEO_FPS", "30"))
    
    print(f"Video settings: {video_width}x{video_height} @ {video_fps} FPS")
    
    indices_to_try = [camera_index]
    if camera_index != 0:
        indices_to_try.append(0)
    if camera_index != 1:
        indices_to_try.append(1)
    if camera_index != 2:
        indices_to_try.append(2)
    
    for idx in indices_to_try:
        print(f"Trying camera index {idx}...")
        test_cap = cv2.VideoCapture(idx)
        if test_cap.isOpened():
            # Set video quality settings
            test_cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
            test_cap.set(cv2.CAP_PROP_FRAME_WIDTH, video_width)
            test_cap.set(cv2.CAP_PROP_FRAME_HEIGHT, video_height)
            test_cap.set(cv2.CAP_PROP_FPS, video_fps)
            
            # Try to read a frame to verify it actually works
            ret, test_frame = test_cap.read()
            if ret and test_frame is not None:
                cap = test_cap
                working_index = idx
                print(f"✓ Successfully opened camera at index {idx}")
                break
            else:
                test_cap.release()
        else:
            test_cap.release()
    
    if cap is None or not cap.isOpened():
        print(f"Error: Could not open any camera. Tried indices: {indices_to_try}")
        print("Please check that your camera is connected and not being used by another application.")
        return
    
    camera_index = working_index
    
    # Get actual camera resolution (may differ from requested)
    actual_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or video_width
    actual_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or video_height
    actual_fps = int(cap.get(cv2.CAP_PROP_FPS)) or video_fps
    
    print(f"Actual camera resolution: {actual_width}x{actual_height} @ {actual_fps} FPS")
    print(
        f"Using camera index {camera_index} with model {model_name}.\n"
        f"Detection mode: {target_name_for_print}\n"
        "Press 'q' to quit."
    )
    
    # Check if recording is enabled
    record_video = os.environ.get("RECORD_VIDEO", "0") == "1"
    video_writer = None
    first_frame = None
    use_first_frame = False
    video_path = os.environ.get("RECORD_VIDEO_PATH", "output.mp4")
    width = video_width
    height = video_height
    fps = video_fps
    if record_video:
        # Try different codecs in order of Teams/MP4 compatibility
        codecs = [
            ('H264', cv2.VideoWriter_fourcc(*'H264')),
            ('avc1', cv2.VideoWriter_fourcc(*'avc1')),
            ('X264', cv2.VideoWriter_fourcc(*'X264')),
            ('mp4v', cv2.VideoWriter_fourcc(*'mp4v')),
            ('MJPG', cv2.VideoWriter_fourcc(*'MJPG')),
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
            print("Error: Could not initialize video writer. Recording disabled.")
            record_video = False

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

        # Run YOLO; apply class filter only if specified
        results = model(
            frame,
            conf=CONF_THRESH,
            classes=class_filter,   # None -> all classes; [id] -> only that class
            verbose=False,
        )
        result = results[0]

        annotated_frame = result.plot()
        
        # Write frame to video if recording
        if video_writer is not None and video_writer.isOpened():
            # Ensure frame matches video dimensions
            if annotated_frame.shape[:2] != (height, width):
                annotated_frame = cv2.resize(annotated_frame, (width, height))
            video_writer.write(annotated_frame)

        window_title = f"YOLOv8 - {target_name_for_print} (cam {camera_index})"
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
        if record_video:
            print(f"Recording saved to: {video_path}")
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()


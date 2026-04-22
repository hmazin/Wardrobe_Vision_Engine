# GUI Launcher Categories Summary

This document provides a comprehensive overview of all categories available in the "Select Category" dropdown menu of the GUI Launcher (`gui_launcher.py`), along with detailed explanations of each script within each category.

---

## 1. Real-time Detection

This category contains scripts for real-time object detection, segmentation, and classification using various models. These scripts process live video feeds from your camera and display results in real-time.

### Scripts in this Category:

#### 🎯 Basic YOLO Detection
- **File**: `detect_basic.py`
- **Description**: Real-time object detection using YOLOv8x (all COCO classes)
- **Model Required**: Yes (Pretrained - yolov8x.pt)
- **Use Case**: General-purpose object detection for all 80 COCO classes. Best for detecting common objects like people, vehicles, animals, etc.

#### 👤 Object Identification (Filtered)
- **File**: `detect_object.py`
- **Description**: Object detection with class filtering (e.g., person only)
- **Model Required**: Yes (Pretrained - yolov8m.pt)
- **Use Case**: Detect specific object classes only. Useful when you want to focus on particular objects like "person", "car", "dog", etc.

#### 👕 Garment Detection with Colors
- **File**: `detect_garment.py`
- **Description**: Custom garment detection (6 classes) with color identification
- **Model Required**: Yes (Trained model - custom DeepFashion2 model)
- **Use Case**: Specialized detection for fashion items: top, outerwear, shorts, trousers, skirt, dress. Also identifies the color of each detected garment.

#### 🌈 Object Detection with Colors
- **File**: `detect_object_colors.py`
- **Description**: General object detection with color analysis
- **Model Required**: Yes (Pretrained - yolov8x.pt)
- **Use Case**: Detects objects from COCO classes and identifies their dominant colors. Useful for color-based object analysis.

#### 🎨 Segmentation with Colors
- **File**: `detect_segmentation_colors.py`
- **Description**: Segmentation-based detection with accurate color extraction
- **Model Required**: Yes (Segmentation model - yolov8x-seg.pt)
- **Use Case**: Provides pixel-level segmentation masks for objects and extracts accurate colors from the segmented regions. More precise than bounding box-based color detection.

#### 🎓 Trained YOLO Model
- **File**: `detect_custom.py`
- **Description**: Run inference with custom trained model
- **Model Required**: Yes (Trained model - user's custom model)
- **Use Case**: Use your own trained YOLO model for custom object detection tasks. Load any `.pt` model file you've trained.

#### 👗 Fashion-MNIST Classifier
- **File**: `fashion_mnist_camera.py`
- **Description**: Fashion-MNIST classification using custom CNN
- **Model Required**: No (uses fashion_mnist_cnn.pth)
- **Use Case**: Classifies fashion items into 10 categories: T-shirt, Trouser, Pullover, Dress, Coat, Sandal, Shirt, Sneaker, Bag, Ankle boot. Uses a custom CNN model.

#### 🎯 SAM Interactive Segmentation
- **File**: `detect_sam_interactive.py`
- **Description**: Interactive segmentation using Meta's SAM (click/box to segment)
- **Model Required**: Yes (SAM model - vit_b/vit_l/vit_h)
- **Use Case**: Click on objects in the video to get precise segmentation masks. You can click multiple points or draw a bounding box to segment objects interactively.

#### 🔬 YOLO + SAM Hybrid Detection
- **File**: `detect_yolo_sam_hybrid.py`
- **Description**: YOLO detection enhanced with SAM segmentation for precise masks
- **Model Required**: Yes (YOLO pretrained + SAM model)
- **Use Case**: Combines YOLO's fast detection with SAM's precise segmentation. YOLO detects objects, then SAM creates accurate masks for each detection.

#### 📝 SAM Text-Interactive Segmentation
- **File**: `detect_sam_text_interactive.py`
- **Description**: Enter text (e.g., 'red t-shirt') to segment only matching objects with SAM
- **Model Required**: Yes (YOLO pretrained + SAM model)
- **Use Case**: Type natural language descriptions like "red t-shirt" or "blue dress" to automatically detect and segment only objects matching your description. Uses YOLO for detection and SAM for precise segmentation with red contour outlines.

#### ⚡ SAM2 Live Segmentation
- **File**: `detect_sam2_live.py`
- **Description**: Real-time segmentation with SAM2 (YOLO + SAM) - optimized for live video
- **Model Required**: Yes (YOLO pretrained + SAM model)
- **Use Case**: Real-time segmentation optimized for live video. Includes adjustable video quality settings (resolution and FPS) for performance tuning. Lower quality = faster processing.

#### ⚡ FastSAM Live Segmentation
- **File**: `detect_fastsam_live.py`
- **Description**: Real-time segmentation with FastSAM - fast and accurate masks for text-filtered objects
- **Model Required**: No
- **Use Case**: Fast real-time segmentation using FastSAM model. Supports text-based filtering similar to SAM Text-Interactive but optimized for speed. Note: May have compatibility issues with newer ultralytics versions.

#### 🎬 SAM3 Video Processing
- **File**: `detect_sam3_video.py`
- **Description**: Record 10 sec video, then process with SAM3 text prompts (more stable)
- **Model Required**: No
- **Use Case**: Records 10 seconds of video, then processes it offline with SAM3 using text prompts. More stable than live processing. Good for batch processing or when you need high-quality results.

#### 🖥️ SAM3 Video GUI
- **File**: `sam3_video_gui.py`
- **Description**: GUI: Record video, enter text prompt, and process with SAM3 (interactive)
- **Model Required**: No
- **Use Case**: Interactive GUI for SAM3 video processing. Record video, enter a text prompt, process, and view the results all within a single interface. Best for interactive video segmentation workflows.

---

## 2. Model Training

This category contains scripts for training custom YOLO models on datasets. These scripts are used to create your own detection models.

### Scripts in this Category:

#### 🏋️ Train DeepFashion2 Model
- **File**: `train_deepfashion2.py`
- **Description**: Train YOLOv8 on DeepFashion2 dataset (6 garment classes)
- **Model Required**: No
- **Use Case**: Train a YOLO model on the DeepFashion2 dataset to detect 6 garment classes: top, outerwear, shorts, trousers, skirt, dress. This is the primary training script for garment detection.

#### 🏋️ Train DeepFashion2 V2
- **File**: `train_deepfashion2_v2.py`
- **Description**: Alternative training script (V2)
- **Model Required**: No
- **Use Case**: Alternative version of the DeepFashion2 training script. May have different configurations or improvements. Use this if the primary training script doesn't meet your needs.

---

## 3. Data Conversion

This category contains scripts for converting datasets from various formats to YOLO format, which is required for training YOLO models.

### Scripts in this Category:

#### 🔄 Convert DeepFashion2 to YOLO
- **File**: `convert_deepfashion2_to_yolo.py`
- **Description**: Convert DeepFashion2 dataset from Kaggle format to YOLO
- **Model Required**: No
- **Use Case**: Converts the DeepFashion2 dataset (typically downloaded from Kaggle) from its original format to YOLO format (normalized bounding boxes in text files). Required before training on DeepFashion2.

#### 🔄 Convert ModaNet to YOLO
- **File**: `convert_modanet.py`
- **Description**: Convert ModaNet COCO annotations to YOLO format
- **Model Required**: No
- **Use Case**: Converts ModaNet dataset annotations from COCO format (JSON) to YOLO format. ModaNet is another fashion dataset that can be used for training.

#### 🧹 Clean ModaNet Annotations
- **File**: `clean_modanet_coco.py`
- **Description**: Remove invalid bounding boxes from ModaNet annotations
- **Model Required**: No
- **Use Case**: Removes invalid or corrupted bounding boxes from ModaNet annotations. Use this to clean up the dataset before training to avoid errors.

#### 🔗 Link ModaNet Images
- **File**: `link_modanet_images.py`
- **Description**: Create symbolic links for ModaNet images
- **Model Required**: No
- **Use Case**: Creates symbolic links to ModaNet images, which is useful for organizing datasets without duplicating large image files. Helps manage disk space when working with multiple dataset formats.

---

## 4. Utilities

This category contains utility scripts that help with various tasks like viewing model information, converting videos, and other helper functions.

### Scripts in this Category:

#### 📋 Show Model Classes
- **File**: `show_classes.py`
- **Description**: Display available classes in YOLOv8x model
- **Model Required**: No
- **Use Case**: Lists all 80 COCO classes available in the YOLOv8x model. Useful for reference when filtering or identifying which classes a model can detect.

#### 🎬 Convert Videos to Teams Format
- **File**: `convert_videos_to_teams.py`
- **Description**: Convert video files to Teams-compatible MP4 (H.264)
- **Model Required**: No
- **Use Case**: Converts video files to Microsoft Teams-compatible format (MP4 with H.264 codec). Useful when you need to share recorded videos via Teams and encounter compatibility issues.

---

## Summary

The GUI Launcher organizes scripts into 4 main categories:

1. **Real-time Detection** (14 scripts): Live video processing with various detection, segmentation, and classification models
2. **Model Training** (2 scripts): Training custom YOLO models on fashion datasets
3. **Data Conversion** (4 scripts): Converting datasets to YOLO format for training
4. **Utilities** (2 scripts): Helper tools for viewing information and converting files

Each script is designed for a specific use case, from general object detection to specialized garment identification, interactive segmentation, and model training workflows.

---

*Last Updated: December 2024*


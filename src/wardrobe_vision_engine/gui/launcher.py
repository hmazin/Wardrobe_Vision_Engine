#!/usr/bin/env python3
"""
Wardrobe Vision Engine — GUI launcher.
Launches detection, training, and data-prep modules via `python -m ...`.
"""

import tkinter as tk
from tkinter import ttk, scrolledtext, messagebox, filedialog
import subprocess
import os
import sys
import json
from pathlib import Path
from datetime import datetime

from wardrobe_vision_engine.core.config import PROJECT_ROOT, DETECT_RUNS_DIR, SEGMENT_RUNS_DIR

CONFIG_FILE = PROJECT_ROOT / "gui_config.json"

# Map legacy root script filename → `python -m` module (must expose main()).
SCRIPT_MODULE_MAP = {
    "detect_basic.py": "wardrobe_vision_engine.detect.basic",
    "detect_object.py": "wardrobe_vision_engine.detect.object_detect",
    "detect_garment.py": "wardrobe_vision_engine.detect.garment",
    "detect_object_colors.py": "wardrobe_vision_engine.detect.object_colors",
    "detect_segmentation_colors.py": "wardrobe_vision_engine.detect.segmentation_colors",
    "detect_custom.py": "wardrobe_vision_engine.detect.custom",
    "detect_qr_datamatrix.py": "wardrobe_vision_engine.detect.qr_datamatrix",
    "fashion_mnist_camera.py": "wardrobe_vision_engine.detect.fashion_mnist",
    "detect_sam_interactive.py": "wardrobe_vision_engine.detect.sam_interactive",
    "detect_yolo_sam_hybrid.py": "wardrobe_vision_engine.detect.yolo_sam_hybrid",
    "detect_sam_text_interactive.py": "wardrobe_vision_engine.detect.sam_text_interactive",
    "detect_sam2_live.py": "wardrobe_vision_engine.detect.sam_stack_live",
    "detect_fastsam_live.py": "wardrobe_vision_engine.detect.fastsam_live",
    "detect_sam3_text.py": "wardrobe_vision_engine.detect.sam3_text",
    "detect_sam3_video.py": "wardrobe_vision_engine.detect.sam3_video",
    "sam3_video_gui.py": "wardrobe_vision_engine.gui.sam3_video_gui",
    "train_deepfashion2.py": "wardrobe_vision_engine.train.deepfashion2",
    "train_modanet_segmentation.py": "wardrobe_vision_engine.train.modanet_segmentation",
    "train_deepfashion2_v2.py": "wardrobe_vision_engine.train.deepfashion2_v2",
    "convert_deepfashion2_to_yolo.py": "wardrobe_vision_engine.data.convert_deepfashion2",
    "convert_modanet.py": "wardrobe_vision_engine.data.convert_modanet",
    "convert_modanet_segmentation.py": "wardrobe_vision_engine.data.convert_modanet_segmentation",
    "clean_modanet_coco.py": "wardrobe_vision_engine.data.clean_modanet_coco",
    "link_modanet_images.py": "wardrobe_vision_engine.data.link_modanet_images",
    "link_modanet_segmentation_images.py": "wardrobe_vision_engine.data.link_modanet_segmentation_images",
    "show_classes.py": "wardrobe_vision_engine.utils.show_classes",
    "convert_videos_to_teams.py": "wardrobe_vision_engine.utils.convert_videos",
    "download_sam_checkpoints.py": "wardrobe_vision_engine.utils.download_checkpoints",
    "cleanup_corrupted_videos.py": "wardrobe_vision_engine.utils.cleanup_corrupted_videos",
    "evaluate_modanet_per_class.py": "wardrobe_vision_engine.train.evaluate_modanet",
    "get_per_class_metrics.py": "wardrobe_vision_engine.train.get_per_class_metrics",
}


def _command_for_script(script: dict) -> list[str] | None:
    """Build argv to run a script. Returns None if a file-based script is missing on disk."""
    mod = SCRIPT_MODULE_MAP.get(script["file"])
    if mod:
        return [sys.executable, "-m", mod]
    path = PROJECT_ROOT / script["file"]
    if not path.is_file():
        return None
    return [sys.executable, str(path)]


class ModelManager:
    """Manages model discovery and configuration."""
    
    def __init__(self, project_root):
        self.project_root = project_root
        self.models = {}
        self.scan_models()
    
    def scan_models(self):
        """Scan for all .pt model files in the project."""
        self.models = {}
        
        # Scan root directory
        for pt_file in self.project_root.glob("*.pt"):
            self._add_model(pt_file)
        
        # Scan runs directory
        runs_dir = self.project_root / "runs"
        if runs_dir.exists():
            for pt_file in runs_dir.rglob("*.pt"):
                self._add_model(pt_file)
        
        # Scan Seg_Models directory for segmentation models
        seg_models_dir = self.project_root / "Seg_Models"
        if seg_models_dir.exists():
            for pt_file in seg_models_dir.rglob("*.pt"):
                self._add_model(pt_file)
        
        # Also check common external run locations
        external_paths = [DETECT_RUNS_DIR, SEGMENT_RUNS_DIR]
        
        for ext_path in external_paths:
            if ext_path.exists():
                for pt_file in ext_path.rglob("*.pt"):
                    self._add_model(pt_file)
    
    def _add_model(self, model_path):
        """Add a model to the collection."""
        try:
            rel_path = model_path.relative_to(self.project_root) if model_path.is_relative_to(self.project_root) else model_path
            model_name = model_path.stem
            
            # Determine model type
            model_type = "unknown"
            if "seg" in model_name.lower():
                model_type = "segmentation"
            elif any(x in model_name for x in ["best", "last"]):
                model_type = "trained"
            elif any(x in model_name for x in ["yolov8", "yolo11"]):
                model_type = "pretrained"
            
            # Get file size
            size_mb = model_path.stat().st_size / (1024 * 1024)
            
            # Get modification time
            mod_time = datetime.fromtimestamp(model_path.stat().st_mtime)
            
            self.models[str(model_path)] = {
                "name": model_name,
                "path": str(model_path),
                "relative_path": str(rel_path),
                "type": model_type,
                "size_mb": round(size_mb, 2),
                "modified": mod_time.strftime("%Y-%m-%d %H:%M"),
                "exists": model_path.exists()
            }
        except Exception as e:
            print(f"Error adding model {model_path}: {e}")
    
    def get_models_by_type(self, model_type=None):
        """Get models filtered by type."""
        if model_type is None:
            return self.models
        return {k: v for k, v in self.models.items() if v["type"] == model_type}
    
    def get_model_info(self, model_path):
        """Get information about a specific model."""
        return self.models.get(model_path, None)


class ScriptLauncher:
    """Main GUI application for launching project scripts."""
    
    def __init__(self, root):
        self.root = root
        self.root.title("Wardrobe Vision Engine")
        self.root.geometry("1500x950")
        self.root.configure(bg='#f0f0f0')
        
        # Store running processes
        self.running_processes = {}
        self.running_script_file = None  # Track which script file is currently running
        self.running_script_index = None  # Track the index of running script in listbox
        
        # Initialize model manager
        self.model_manager = ModelManager(PROJECT_ROOT)
        
        # Load configuration
        self.config = self.load_config()
        
        # Define script categories with model requirements (for Scripts tab)
        self.scripts = {
            "Real-time Detection": [
                {
                    "name": "Basic YOLO Detection",
                    "file": "detect_basic.py",
                    "description": "Real-time object detection using YOLOv8x model. Detects all 80 COCO classes including people, vehicles, animals, and everyday objects. Displays bounding boxes with class labels and confidence scores. Best for general-purpose object detection when you need to detect multiple object types simultaneously. Uses the largest YOLOv8 model (x) for maximum accuracy.",
                    "icon": "🎯",
                    "requires_model": True,
                    "model_type": "pretrained",
                    "default_model": "yolov8x.pt"
                },
                {
                    "name": "Object Identification (Filtered)",
                    "file": "detect_object.py",
                    "description": "Object detection with class filtering capability. Detects objects from COCO classes but only displays those matching your filter criteria. For example, filter to show only 'person' detections. Uses YOLOv8m (medium) model for balanced speed and accuracy. Useful when you want to focus on specific object types and reduce visual clutter from other detections.",
                    "icon": "👤",
                    "requires_model": True,
                    "model_type": "pretrained",
                    "default_model": "yolov8m.pt"
                },
                {
                    "name": "Garment Detection with Colors",
                    "file": "detect_garment.py",
                    "description": "Specialized garment detection trained on DeepFashion2 dataset. Detects 6 garment classes: top, outerwear, shorts, trousers, skirt, and dress. Automatically identifies the dominant color of each detected garment using color analysis. Displays bounding boxes with garment type and color name. Requires a custom trained model. Perfect for fashion and clothing analysis applications.",
                    "icon": "👕",
                    "requires_model": True,
                    "model_type": "trained",
                    "default_model": None
                },
                {
                    "name": "Segmentation with Colors",
                    "file": "detect_segmentation_colors.py",
                    "description": "Pixel-level segmentation with accurate color extraction. Uses YOLOv8 segmentation model to create precise masks for each detected object. Color analysis is performed only on pixels within the segmentation mask, providing more accurate color identification than bounding box-based methods. Displays colored masks, contours, and color-coded labels. Best when you need precise object boundaries and accurate color information.",
                    "icon": "🎨",
                    "requires_model": True,
                    "model_type": "segmentation",
                    "default_model": "Seg_Models/yolo11x-seg.pt"
                },
                {
                    "name": "Trained YOLO Model",
                    "file": "detect_custom.py",
                    "description": "Run inference with your own custom trained YOLO model. Load any .pt model file you've trained on your own dataset. Supports all YOLO model formats (YOLOv5, YOLOv8, YOLOv11). Displays detections with your custom class names. Perfect for domain-specific applications where you've trained a model on specialized data. You can assign your trained model in the Models tab.",
                    "icon": "🎓",
                    "requires_model": True,
                    "model_type": "trained",
                    "default_model": None
                },
                {
                    "name": "QR & DataMatrix Detection",
                    "file": "detect_qr_datamatrix.py",
                    "description": "Real-time detection of QR codes, barcodes, and DataMatrix codes from camera feed. Uses YOLO model for primary detection (if model provided) with OpenCV/pyzbar as fallback. Displays bounding boxes around detected codes. Supports YOLO models trained on barcode datasets. If no YOLO model is specified, falls back to OpenCV/pyzbar detection methods. Useful for inventory management, product tracking, or any application requiring barcode scanning.",
                    "icon": "📱",
                    "requires_model": False,
                    "model_type": None
                },
                {
                    "name": "Fashion-MNIST Classifier",
                    "file": "fashion_mnist_camera.py",
                    "description": "Fashion item classification using a custom CNN trained on Fashion-MNIST dataset. Classifies fashion items into 10 categories: T-shirt, Trouser, Pullover, Dress, Coat, Sandal, Shirt, Sneaker, Bag, and Ankle boot. Uses a lightweight CNN model optimized for real-time classification. Best for simple fashion item recognition tasks. Note: This is a classification model, not detection - it classifies the entire frame.",
                    "icon": "👗",
                    "requires_model": False,
                    "model_type": None,
                    "default_model": "fashion_mnist_cnn.pth"
                },
                {
                    "name": "SAM Interactive Segmentation",
                    "file": "detect_sam_interactive.py",
                    "description": "Interactive segmentation using Meta's Segment Anything Model (SAM). Click on objects in the video to get precise pixel-level segmentation masks. You can click multiple points on the same object or draw a bounding box to refine the segmentation. SAM provides state-of-the-art segmentation accuracy. Supports three model sizes: vit_b (balanced), vit_l (large), vit_h (huge). Best for precise object segmentation when you need pixel-perfect masks.",
                    "icon": "🎯",
                    "requires_model": True,
                    "model_type": "sam",
                    "default_model": None,
                    "sam_model_type": "vit_b"
                },
                {
                    "name": "YOLO + SAM Hybrid Detection",
                    "file": "detect_yolo_sam_hybrid.py",
                    "description": "Combines YOLO's fast object detection with SAM's precise segmentation. YOLO first detects objects and provides bounding boxes, then SAM creates accurate segmentation masks for each detection. This hybrid approach gives you both speed (from YOLO) and precision (from SAM). Displays bounding boxes, segmentation masks, and labels. Perfect when you need fast detection with high-quality segmentation masks. Uses YOLOv8x for detection and SAM for segmentation.",
                    "icon": "🔬",
                    "requires_model": True,
                    "model_type": "pretrained",
                    "default_model": "yolov8x.pt",
                    "sam_model_type": "vit_b"
                },
                {
                    "name": "SAM Text-Interactive Segmentation",
                    "file": "detect_sam_text_interactive.py",
                    "description": "Text-based interactive segmentation using natural language descriptions. Enter text prompts like 'red t-shirt', 'blue dress', or 'black trousers' to automatically detect and segment only objects matching your description. Uses YOLO for initial detection, then filters by color and class using text parsing, and finally applies SAM for precise segmentation with red contour outlines. Supports both COCO classes and custom garment classes. Ideal for fashion applications where you want to find specific colored clothing items.",
                    "icon": "📝",
                    "requires_model": True,
                    "model_type": "pretrained",
                    "default_model": "yolov8x.pt",
                    "sam_model_type": "vit_b"
                },
                {
                    "name": "SAM2 Live Segmentation",
                    "file": "detect_sam2_live.py",
                    "description": "Real-time segmentation optimized for live video streams. Uses YOLO for fast object detection combined with SAM (Segment Anything Model) for precise segmentation. Includes adjustable video quality settings (resolution and FPS) to balance performance and accuracy. Lower quality settings (e.g., 640x480 @ 15fps) provide faster processing. Supports text-based filtering to segment only matching objects. Displays segmentation masks with colored overlays. Best for real-time applications requiring both speed and segmentation quality.",
                    "icon": "⚡",
                    "requires_model": True,
                    "model_type": "pretrained",
                    "default_model": "yolov8x.pt",
                    "sam_model_type": "vit_b"
                },
                {
                    "name": "FastSAM Live Segmentation",
                    "file": "detect_fastsam_live.py",
                    "description": "Real-time segmentation using FastSAM, a faster alternative to SAM. Provides fast and accurate segmentation masks for text-filtered objects. FastSAM is optimized for speed while maintaining good segmentation quality. Supports text-based filtering similar to SAM Text-Interactive. Note: May have compatibility issues with newer ultralytics versions - if you encounter errors, consider using SAM2 Live Segmentation instead. Best for applications requiring real-time segmentation with faster processing than standard SAM.",
                    "icon": "⚡",
                    "requires_model": False,
                    "model_type": None,
                    "default_model": None,
                    "sam_model_type": None
                },
                {
                    "name": "SAM3 Video Processing",
                    "file": "detect_sam3_video.py",
                    "description": "Offline video processing with SAM3 using text prompts. Records 10 seconds of video from your camera, then processes it with SAM3 using natural language text prompts. SAM3 is Meta's latest segmentation model with improved video understanding. More stable than live processing as it processes the entire video at once. Supports text prompts like 'person', 'red t-shirt', etc. Saves both raw and processed videos. Best for batch processing or when you need high-quality results without real-time constraints.",
                    "icon": "🎬",
                    "requires_model": False,
                    "model_type": None,
                    "default_model": None,
                    "sam_model_type": None
                },
                {
                    "name": "SAM3 Video GUI",
                    "file": "sam3_video_gui.py",
                    "description": "Interactive GUI application for SAM3 video processing. Provides a complete workflow: record video with preview, enter text prompts, process with SAM3, and view results. Features separate sections for recording, text input, and processing. Includes visual feedback during all stages. Can view processed videos directly from the GUI using external media players. Handles CUDA memory management automatically. Perfect for interactive video segmentation workflows where you want full control over the recording and processing process.",
                    "icon": "🖥️",
                    "requires_model": False,
                    "model_type": None,
                    "default_model": None,
                    "sam_model_type": None
                }
            ],
            "Model Training": [
                {
                    "name": "Train DeepFashion2 Model",
                    "file": "train_deepfashion2.py",
                    "description": "Train a YOLOv8 model on the DeepFashion2 dataset. This script trains a custom object detection model to recognize 6 garment classes: top, outerwear, shorts, trousers, skirt, and dress. The DeepFashion2 dataset must be converted to YOLO format first using the conversion script. Training includes data augmentation, validation, and model checkpointing. The trained model can be used with the Garment Detection script. Supports GPU acceleration for faster training.",
                    "icon": "🏋️",
                    "requires_model": False
                },
                {
                    "name": "Train DeepFashion2 V2",
                    "file": "train_deepfashion2_v2.py",
                    "description": "Alternative training script for DeepFashion2 dataset (Version 2). This is an updated version of the training script with potential improvements in training configuration, data loading, or augmentation strategies. Use this if the primary training script doesn't meet your needs or if you want to try different training parameters. Same functionality as the primary script but may have different default settings or optimizations.",
                    "icon": "🏋️",
                    "requires_model": False
                }
            ],
            "Data Conversion": [
                {
                    "name": "Convert DeepFashion2 to YOLO",
                    "file": "convert_deepfashion2_to_yolo.py",
                    "description": "Convert DeepFashion2 dataset from Kaggle format to YOLO format. The DeepFashion2 dataset typically comes in a custom format with separate annotation files. This script processes the dataset structure, extracts bounding box annotations, and converts them to YOLO's normalized format (class_id center_x center_y width height). Also organizes images and labels into train/val/test splits. Required before training a model on DeepFashion2 data.",
                    "icon": "🔄",
                    "requires_model": False
                },
                {
                    "name": "Convert ModaNet to YOLO",
                    "file": "convert_modanet.py",
                    "description": "Convert ModaNet dataset from COCO annotation format to YOLO format. ModaNet is a fashion dataset with COCO-style JSON annotations. This script parses the COCO JSON files, extracts bounding boxes and class labels, and converts them to YOLO format. Handles class mapping between ModaNet and YOLO class systems. Useful when working with ModaNet dataset for fashion-related training tasks.",
                    "icon": "🔄",
                    "requires_model": False
                },
                {
                    "name": "Clean ModaNet Annotations",
                    "file": "clean_modanet_coco.py",
                    "description": "Remove invalid or corrupted bounding boxes from ModaNet annotations. Some annotations may have invalid coordinates (e.g., negative values, outside image bounds, zero width/height). This script validates all bounding boxes, removes invalid ones, and saves cleaned annotation files. Prevents training errors caused by corrupted data. Run this after converting ModaNet to ensure data quality before training.",
                    "icon": "🧹",
                    "requires_model": False
                },
                {
                    "name": "Link ModaNet Images",
                    "file": "link_modanet_images.py",
                    "description": "Create symbolic links for ModaNet images to organize the dataset without duplicating large image files. Useful when ModaNet images are stored in a different location or when you need to reorganize the dataset structure. Symbolic links save disk space while maintaining the expected directory structure for training scripts. Helps manage datasets efficiently when working with multiple dataset formats or locations.",
                    "icon": "🔗",
                    "requires_model": False
                }
            ],
            "Utilities": [
                {
                    "name": "Show Model Classes",
                    "file": "show_classes.py",
                    "description": "Display all available classes in the YOLOv8x model. Lists all 80 COCO classes that the model can detect, including their class IDs and names. Useful for reference when filtering detections or understanding what objects the model can recognize. Shows classes like person, car, dog, cat, bicycle, etc. Helpful for developers and users who want to know what detection capabilities are available.",
                    "icon": "📋",
                    "requires_model": False
                },
                {
                    "name": "Convert Videos to Teams Format",
                    "file": "convert_videos_to_teams.py",
                    "description": "Convert video files to Microsoft Teams-compatible format. Teams requires MP4 files with H.264 video codec and AAC audio codec. This script converts any video format to Teams-compatible MP4, ensuring proper codec settings. Useful when you need to share recorded detection videos via Teams and encounter compatibility issues. Handles batch conversion of multiple video files.",
                    "icon": "🎬",
                    "requires_model": False
                }
            ]
        }
        
        # Define Control Panel categories (better organized by workflow/use case)
        self.control_panel_scripts = {
            "Quick Detection": [
                {
                    "name": "Basic YOLO Detection",
                    "file": "detect_basic.py",
                    "description": "Real-time object detection using YOLOv8x model. Detects all 80 COCO classes including people, vehicles, animals, and everyday objects. Displays bounding boxes with class labels and confidence scores. Best for general-purpose object detection when you need to detect multiple object types simultaneously. Uses the largest YOLOv8 model (x) for maximum accuracy.",
                    "icon": "🎯",
                    "requires_model": True,
                    "model_type": "pretrained",
                    "default_model": "yolov8x.pt"
                },
                {
                    "name": "Object Identification (Filtered)",
                    "file": "detect_object.py",
                    "description": "Object detection with class filtering capability. Detects objects from COCO classes but only displays those matching your filter criteria. For example, filter to show only 'person' detections. Uses YOLOv8m (medium) model for balanced speed and accuracy. Useful when you want to focus on specific object types and reduce visual clutter from other detections.",
                    "icon": "👤",
                    "requires_model": True,
                    "model_type": "pretrained",
                    "default_model": "yolov8m.pt"
                },
                {
                    "name": "Segmentation with Colors",
                    "file": "detect_segmentation_colors.py",
                    "description": "Pixel-level segmentation with accurate color extraction. Uses YOLOv8 segmentation model to create precise masks for each detected object. Color analysis is performed only on pixels within the segmentation mask, providing more accurate color identification than bounding box-based methods. Displays colored masks, contours, and color-coded labels. Best when you need precise object boundaries and accurate color information.",
                    "icon": "🎨",
                    "requires_model": True,
                    "model_type": "segmentation",
                    "default_model": "Seg_Models/yolov8x-seg.pt"
                },
                {
                    "name": "QR & DataMatrix Detection",
                    "file": "detect_qr_datamatrix.py",
                    "description": "Real-time detection of QR codes, barcodes, and DataMatrix codes from camera feed. Uses YOLO model for primary detection (if model provided) with OpenCV/pyzbar as fallback. Displays bounding boxes around detected codes. Supports YOLO models trained on barcode datasets. If no YOLO model is specified, falls back to OpenCV/pyzbar detection methods. Useful for inventory management, product tracking, or any application requiring barcode scanning.",
                    "icon": "📱",
                    "requires_model": False,
                    "model_type": None
                },
            ],
            "Fashion & Style Analysis": [
                {
                    "name": "Trained YOLO Model",
                    "file": "detect_custom.py",
                    "description": "Run inference with your own custom trained YOLO model. Load any .pt model file you've trained on your own dataset. Supports all YOLO model formats (YOLOv5, YOLOv8, YOLOv11). Displays detections with your custom class names. Perfect for domain-specific applications where you've trained a model on specialized data. You can assign your trained model in the Models tab.",
                    "icon": "🎓",
                    "requires_model": True,
                    "model_type": "trained",
                    "default_model": None
                },
                {
                    "name": "QR & DataMatrix Detection",
                    "file": "detect_qr_datamatrix.py",
                    "description": "Real-time detection of QR codes, barcodes, and DataMatrix codes from camera feed. Uses YOLO model for primary detection (if model provided) with OpenCV/pyzbar as fallback. Displays bounding boxes around detected codes. Supports YOLO models trained on barcode datasets. If no YOLO model is specified, falls back to OpenCV/pyzbar detection methods. Useful for inventory management, product tracking, or any application requiring barcode scanning.",
                    "icon": "📱",
                    "requires_model": False,
                    "model_type": None
                },
                {
                    "name": "Garment Detection with Colors",
                    "file": "detect_garment.py",
                    "description": "Specialized garment detection trained on DeepFashion2 dataset. Detects 6 garment classes: top, outerwear, shorts, trousers, skirt, and dress. Automatically identifies the dominant color of each detected garment using color analysis. Displays bounding boxes with garment type and color name. Requires a custom trained model. Perfect for fashion and clothing analysis applications.",
                    "icon": "👕",
                    "requires_model": True,
                    "model_type": "trained",
                    "default_model": None
                },
                {
                    "name": "Fashion-MNIST Classifier",
                    "file": "fashion_mnist_camera.py",
                    "description": "Fashion item classification using a custom CNN trained on Fashion-MNIST dataset. Classifies fashion items into 10 categories: T-shirt, Trouser, Pullover, Dress, Coat, Sandal, Shirt, Sneaker, Bag, and Ankle boot. Uses a lightweight CNN model optimized for real-time classification. Best for simple fashion item recognition tasks. Note: This is a classification model, not detection - it classifies the entire frame.",
                    "icon": "👗",
                    "requires_model": False,
                    "model_type": None,
                    "default_model": "fashion_mnist_cnn.pth"
                }
            ],
            "Advanced Segmentation": [
                {
                    "name": "SAM Interactive Segmentation",
                    "file": "detect_sam_interactive.py",
                    "description": "Interactive segmentation using Meta's Segment Anything Model (SAM). Click on objects in the video to get precise pixel-level segmentation masks. You can click multiple points on the same object or draw a bounding box to refine the segmentation. SAM provides state-of-the-art segmentation accuracy. Supports three model sizes: vit_b (balanced), vit_l (large), vit_h (huge). Best for precise object segmentation when you need pixel-perfect masks.",
                    "icon": "🎯",
                    "requires_model": True,
                    "model_type": "sam",
                    "default_model": None,
                    "sam_model_type": "vit_b"
                },
                {
                    "name": "YOLO + SAM Hybrid Detection",
                    "file": "detect_yolo_sam_hybrid.py",
                    "description": "Combines YOLO's fast object detection with SAM's precise segmentation. YOLO first detects objects and provides bounding boxes, then SAM creates accurate segmentation masks for each detection. This hybrid approach gives you both speed (from YOLO) and precision (from SAM). Displays bounding boxes, segmentation masks, and labels. Perfect when you need fast detection with high-quality segmentation masks. Uses YOLOv8x for detection and SAM for segmentation.",
                    "icon": "🔬",
                    "requires_model": True,
                    "model_type": "pretrained",
                    "default_model": "yolov8x.pt",
                    "sam_model_type": "vit_b"
                },
                {
                    "name": "SAM Text-Interactive Segmentation",
                    "file": "detect_sam_text_interactive.py",
                    "description": "Text-based interactive segmentation using natural language descriptions. Enter text prompts like 'red t-shirt', 'blue dress', or 'black trousers' to automatically detect and segment only objects matching your description. Uses YOLO for initial detection, then filters by color and class using text parsing, and finally applies SAM for precise segmentation with red contour outlines. Supports both COCO classes and custom garment classes. Ideal for fashion applications where you want to find specific colored clothing items.",
                    "icon": "📝",
                    "requires_model": True,
                    "model_type": "pretrained",
                    "default_model": "yolov8x.pt",
                    "sam_model_type": "vit_b"
                },
                {
                    "name": "SAM2 Live Segmentation",
                    "file": "detect_sam2_live.py",
                    "description": "Real-time segmentation optimized for live video streams. Uses YOLO for fast object detection combined with SAM (Segment Anything Model) for precise segmentation. Includes adjustable video quality settings (resolution and FPS) to balance performance and accuracy. Lower quality settings (e.g., 640x480 @ 15fps) provide faster processing. Supports text-based filtering to segment only matching objects. Displays segmentation masks with colored overlays. Best for real-time applications requiring both speed and segmentation quality.",
                    "icon": "⚡",
                    "requires_model": True,
                    "model_type": "pretrained",
                    "default_model": "yolov8x.pt",
                    "sam_model_type": "vit_b"
                },
                {
                    "name": "FastSAM Live Segmentation",
                    "file": "detect_fastsam_live.py",
                    "description": "Real-time segmentation using FastSAM, a faster alternative to SAM. Provides fast and accurate segmentation masks for text-filtered objects. FastSAM is optimized for speed while maintaining good segmentation quality. Supports text-based filtering similar to SAM Text-Interactive. Note: May have compatibility issues with newer ultralytics versions - if you encounter errors, consider using SAM2 Live Segmentation instead. Best for applications requiring real-time segmentation with faster processing than standard SAM.",
                    "icon": "⚡",
                    "requires_model": False,
                    "model_type": None,
                    "default_model": None,
                    "sam_model_type": None
                }
            ],
            "Video Processing": [
                {
                    "name": "SAM3 Video Processing",
                    "file": "detect_sam3_video.py",
                    "description": "Offline video processing with SAM3 using text prompts. Records 10 seconds of video from your camera, then processes it with SAM3 using natural language text prompts. SAM3 is Meta's latest segmentation model with improved video understanding. More stable than live processing as it processes the entire video at once. Supports text prompts like 'person', 'red t-shirt', etc. Saves both raw and processed videos. Best for batch processing or when you need high-quality results without real-time constraints.",
                    "icon": "🎬",
                    "requires_model": False,
                    "model_type": None,
                    "default_model": None,
                    "sam_model_type": None
                },
                {
                    "name": "SAM3 Video GUI",
                    "file": "sam3_video_gui.py",
                    "description": "Interactive GUI application for SAM3 video processing. Provides a complete workflow: record video with preview, enter text prompts, process with SAM3, and view results. Features separate sections for recording, text input, and processing. Includes visual feedback during all stages. Can view processed videos directly from the GUI using external media players. Handles CUDA memory management automatically. Perfect for interactive video segmentation workflows where you want full control over the recording and processing process.",
                    "icon": "🖥️",
                    "requires_model": False,
                    "model_type": None,
                    "default_model": None,
                    "sam_model_type": None
                }
            ],
            "Training & Development": [
                {
                    "name": "Train DeepFashion2 Model",
                    "file": "train_deepfashion2.py",
                    "description": "Train a YOLOv8 model on the DeepFashion2 dataset. This script trains a custom object detection model to recognize 6 garment classes: top, outerwear, shorts, trousers, skirt, and dress. The DeepFashion2 dataset must be converted to YOLO format first using the conversion script. Training includes data augmentation, validation, and model checkpointing. The trained model can be used with the Garment Detection script. Supports GPU acceleration for faster training.",
                    "icon": "🏋️",
                    "requires_model": False
                },
                {
                    "name": "Train DeepFashion2 V2",
                    "file": "train_deepfashion2_v2.py",
                    "description": "Alternative training script for DeepFashion2 dataset (Version 2). This is an updated version of the training script with potential improvements in training configuration, data loading, or augmentation strategies. Use this if the primary training script doesn't meet your needs or if you want to try different training parameters. Same functionality as the primary script but may have different default settings or optimizations.",
                    "icon": "🏋️",
                    "requires_model": False
                }
            ],
            "Data Management": [
                {
                    "name": "Convert DeepFashion2 to YOLO",
                    "file": "convert_deepfashion2_to_yolo.py",
                    "description": "Convert DeepFashion2 dataset from Kaggle format to YOLO format. The DeepFashion2 dataset typically comes in a custom format with separate annotation files. This script processes the dataset structure, extracts bounding box annotations, and converts them to YOLO's normalized format (class_id center_x center_y width height). Also organizes images and labels into train/val/test splits. Required before training a model on DeepFashion2 data.",
                    "icon": "🔄",
                    "requires_model": False
                },
                {
                    "name": "Convert ModaNet to YOLO",
                    "file": "convert_modanet.py",
                    "description": "Convert ModaNet dataset from COCO annotation format to YOLO format. ModaNet is a fashion dataset with COCO-style JSON annotations. This script parses the COCO JSON files, extracts bounding boxes and class labels, and converts them to YOLO format. Handles class mapping between ModaNet and YOLO class systems. Useful when working with ModaNet dataset for fashion-related training tasks.",
                    "icon": "🔄",
                    "requires_model": False
                },
                {
                    "name": "Clean ModaNet Annotations",
                    "file": "clean_modanet_coco.py",
                    "description": "Remove invalid or corrupted bounding boxes from ModaNet annotations. Some annotations may have invalid coordinates (e.g., negative values, outside image bounds, zero width/height). This script validates all bounding boxes, removes invalid ones, and saves cleaned annotation files. Prevents training errors caused by corrupted data. Run this after converting ModaNet to ensure data quality before training.",
                    "icon": "🧹",
                    "requires_model": False
                },
                {
                    "name": "Link ModaNet Images",
                    "file": "link_modanet_images.py",
                    "description": "Create symbolic links for ModaNet images to organize the dataset without duplicating large image files. Useful when ModaNet images are stored in a different location or when you need to reorganize the dataset structure. Symbolic links save disk space while maintaining the expected directory structure for training scripts. Helps manage datasets efficiently when working with multiple dataset formats or locations.",
                    "icon": "🔗",
                    "requires_model": False
                },
                {
                    "name": "Show Model Classes",
                    "file": "show_classes.py",
                    "description": "Display all available classes in the YOLOv8x model. Lists all 80 COCO classes that the model can detect, including their class IDs and names. Useful for reference when filtering detections or understanding what objects the model can recognize. Shows classes like person, car, dog, cat, bicycle, etc. Helpful for developers and users who want to know what detection capabilities are available.",
                    "icon": "📋",
                    "requires_model": False
                },
                {
                    "name": "Convert Videos to Teams Format",
                    "file": "convert_videos_to_teams.py",
                    "description": "Convert video files to Microsoft Teams-compatible format. Teams requires MP4 files with H.264 video codec and AAC audio codec. This script converts any video format to Teams-compatible MP4, ensuring proper codec settings. Useful when you need to share recorded detection videos via Teams and encounter compatibility issues. Handles batch conversion of multiple video files.",
                    "icon": "🎬",
                    "requires_model": False
                }
            ]
        }
        
        self.setup_ui()
        
    def load_config(self):
        """Load configuration from file."""
        if CONFIG_FILE.exists():
            try:
                with open(CONFIG_FILE, 'r') as f:
                    return json.load(f)
            except:
                return {"model_assignments": {}}
        return {"model_assignments": {}}
    
    def save_config(self):
        """Save configuration to file."""
        try:
            with open(CONFIG_FILE, 'w') as f:
                json.dump(self.config, f, indent=2)
        except Exception as e:
            messagebox.showerror("Error", f"Failed to save configuration: {e}")
    
    def setup_ui(self):
        """Create the user interface."""
        # Header
        header_frame = tk.Frame(self.root, bg='#2c3e50', height=80)
        header_frame.pack(fill=tk.X, padx=0, pady=0)
        header_frame.pack_propagate(False)
        
        title_label = tk.Label(
            header_frame,
            text="Wardrobe Vision Engine",
            font=('Arial', 20, 'bold'),
            bg='#2c3e50',
            fg='white'
        )
        title_label.pack(pady=20)
        
        # Main container with notebook (tabs)
        notebook = ttk.Notebook(self.root)
        notebook.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)
        
        # Tab 1: Script Launcher
        script_frame = tk.Frame(notebook, bg='#f0f0f0')
        notebook.add(script_frame, text="📜 Scripts")
        self.setup_script_tab(script_frame)
        
        # Tab 2: Model Manager
        model_frame = tk.Frame(notebook, bg='#f0f0f0')
        notebook.add(model_frame, text="🤖 Models")
        self.setup_model_tab(model_frame)
        
        # Tab 3: Control Panel
        control_panel_frame = tk.Frame(notebook, bg='#f0f0f0')
        notebook.add(control_panel_frame, text="🎛️ Control Panel")
        self.setup_control_panel_tab(control_panel_frame)
        
        # Set Control Panel as the default tab
        notebook.select(2)  # Index 2 is the Control Panel tab (0=Scripts, 1=Models, 2=Control Panel)
        
        # Status bar
        status_frame = tk.Frame(self.root, bg='#34495e', height=30)
        status_frame.pack(fill=tk.X, side=tk.BOTTOM)
        status_frame.pack_propagate(False)
        
        self.status_label = tk.Label(
            status_frame,
            text="Ready",
            font=('Arial', 10),
            bg='#34495e',
            fg='white',
            anchor=tk.W
        )
        self.status_label.pack(fill=tk.X, padx=10, pady=5)
        
        # Initialize with first category
        self.current_category = "Real-time Detection"
        self.update_script_list()
        
        # Initialize filter status
        if hasattr(self, 'filter_status_label'):
            self.filter_status_label.config(text="No filter - showing all detections", fg='#7f8c8d')
    
    def setup_script_tab(self, parent):
        """Setup the script launcher tab."""
        # Main container
        main_container = tk.Frame(parent, bg='#f0f0f0')
        main_container.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)
        
        # Left panel - Script list
        left_panel = tk.Frame(main_container, bg='white', relief=tk.RAISED, borderwidth=2)
        left_panel.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=(0, 5))
        
        # Category selector
        category_label = tk.Label(
            left_panel,
            text="Select Category:",
            font=('Arial', 12, 'bold'),
            bg='white'
        )
        category_label.pack(pady=(10, 5))
        
        self.category_var = tk.StringVar(value="Real-time Detection")
        category_combo = ttk.Combobox(
            left_panel,
            textvariable=self.category_var,
            values=list(self.scripts.keys()),
            state='readonly',
            font=('Arial', 11),
            width=25
        )
        category_combo.pack(pady=5, padx=10)
        category_combo.bind('<<ComboboxSelected>>', self.on_category_change)
        
        # Script list with scrollbar
        list_frame = tk.Frame(left_panel, bg='white')
        list_frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)
        
        scrollbar = tk.Scrollbar(list_frame)
        scrollbar.pack(side=tk.RIGHT, fill=tk.Y)
        
        self.script_listbox = tk.Listbox(
            list_frame,
            font=('Arial', 11),
            selectmode=tk.SINGLE,
            yscrollcommand=scrollbar.set,
            bg='#fafafa',
            relief=tk.FLAT,
            borderwidth=1,
            selectbackground='#3498db',
            selectforeground='white'
        )
        self.script_listbox.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        self.script_listbox.bind('<<ListboxSelect>>', self.on_script_select)
        self.script_listbox.bind('<Double-Button-1>', self.run_selected_script)
        
        scrollbar.config(command=self.script_listbox.yview)
        
        # Model selection for current script
        self.model_selection_frame = tk.Frame(left_panel, bg='white')
        self.model_selection_frame.pack(fill=tk.X, padx=10, pady=5)
        
        self.model_label = tk.Label(
            self.model_selection_frame,
            text="Model:",
            font=('Arial', 10, 'bold'),
            bg='white'
        )
        self.model_label.pack(side=tk.LEFT, padx=5)
        
        self.model_var = tk.StringVar()
        self.model_combo = ttk.Combobox(
            self.model_selection_frame,
            textvariable=self.model_var,
            state='readonly',
            font=('Arial', 10),
            width=30
        )
        self.model_combo.pack(side=tk.LEFT, padx=5, fill=tk.X, expand=True)
        self.model_combo.bind('<<ComboboxSelected>>', self.on_model_change)
        
        # SAM model selection (for SAM scripts)
        self.sam_model_frame = tk.Frame(left_panel, bg='white')
        self.sam_model_frame.pack(fill=tk.X, padx=10, pady=5)
        
        self.sam_model_label = tk.Label(
            self.sam_model_frame,
            text="SAM Model:",
            font=('Arial', 10, 'bold'),
            bg='white'
        )
        self.sam_model_label.pack(side=tk.LEFT, padx=5)
        
        self.sam_model_var = tk.StringVar(value="vit_b")
        self.sam_model_combo = ttk.Combobox(
            self.sam_model_frame,
            textvariable=self.sam_model_var,
            values=["vit_b", "vit_l", "vit_h"],
            state='readonly',
            font=('Arial', 10),
            width=15
        )
        self.sam_model_combo.pack(side=tk.LEFT, padx=5)
        self.sam_model_frame.pack_forget()  # Hide by default
        
        # Buttons frame
        button_frame = tk.Frame(left_panel, bg='white')
        button_frame.pack(fill=tk.X, padx=10, pady=10)
        
        run_button = tk.Button(
            button_frame,
            text="▶ Run Script",
            command=self.run_selected_script,
            font=('Arial', 11, 'bold'),
            bg='#27ae60',
            fg='white',
            relief=tk.FLAT,
            padx=20,
            pady=8,
            cursor='hand2'
        )
        run_button.pack(side=tk.LEFT, padx=5)
        
        stop_button = tk.Button(
            button_frame,
            text="⏹ Stop",
            command=self.stop_running_script,
            font=('Arial', 11, 'bold'),
            bg='#e74c3c',
            fg='white',
            relief=tk.FLAT,
            padx=20,
            pady=8,
            cursor='hand2'
        )
        stop_button.pack(side=tk.LEFT, padx=5)
        
        # Recording controls
        recording_frame = tk.Frame(left_panel, bg='white')
        recording_frame.pack(fill=tk.X, padx=10, pady=5)
        
        self.record_var = tk.BooleanVar(value=False)
        record_checkbox = tk.Checkbutton(
            recording_frame,
            text="🔴 Record Video",
            variable=self.record_var,
            font=('Arial', 10, 'bold'),
            bg='white',
            fg='#e74c3c',
            activebackground='white',
            activeforeground='#e74c3c'
        )
        record_checkbox.pack(side=tk.LEFT)
        
        self.record_status_label = tk.Label(
            recording_frame,
            text="",
            font=('Arial', 9),
            bg='white',
            fg='#7f8c8d'
        )
        self.record_status_label.pack(side=tk.LEFT, padx=10)
        
        # Video quality controls (for SAM2 and other performance-sensitive scripts)
        quality_frame = tk.Frame(left_panel, bg='white')
        quality_frame.pack(fill=tk.X, padx=10, pady=5)
        
        tk.Label(
            quality_frame,
            text="Video Quality (for SAM2):",
            font=('Arial', 9, 'bold'),
            bg='white',
            fg='#34495e'
        ).pack(side=tk.LEFT, padx=5)
        
        # Resolution
        tk.Label(quality_frame, text="Resolution:", font=('Arial', 9), bg='white').pack(side=tk.LEFT, padx=5)
        self.video_width_var = tk.StringVar(value="640")
        self.video_height_var = tk.StringVar(value="480")
        width_entry = tk.Entry(quality_frame, textvariable=self.video_width_var, width=5, font=('Arial', 9))
        width_entry.pack(side=tk.LEFT, padx=2)
        tk.Label(quality_frame, text="x", font=('Arial', 9), bg='white').pack(side=tk.LEFT)
        height_entry = tk.Entry(quality_frame, textvariable=self.video_height_var, width=5, font=('Arial', 9))
        height_entry.pack(side=tk.LEFT, padx=2)
        
        # FPS
        tk.Label(quality_frame, text="FPS:", font=('Arial', 9), bg='white').pack(side=tk.LEFT, padx=(10, 2))
        self.video_fps_var = tk.StringVar(value="15")
        fps_entry = tk.Entry(quality_frame, textvariable=self.video_fps_var, width=5, font=('Arial', 9))
        fps_entry.pack(side=tk.LEFT, padx=2)
        
        # Info label
        quality_info = tk.Label(
            quality_frame,
            text="(Lower = faster)",
            font=('Arial', 8),
            bg='white',
            fg='#7f8c8d'
        )
        quality_info.pack(side=tk.LEFT, padx=5)
        
        # Right panel - Description and output
        right_panel = tk.Frame(main_container, bg='white', relief=tk.RAISED, borderwidth=2)
        right_panel.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True, padx=(5, 0))
        
        # Filter text input - TOP RIGHT CORNER
        filter_container = tk.Frame(right_panel, bg='#e8f4f8', relief=tk.RAISED, borderwidth=2)
        filter_container.pack(fill=tk.X, padx=10, pady=(10, 5))
        
        filter_header = tk.Frame(filter_container, bg='#e8f4f8')
        filter_header.pack(fill=tk.X, padx=10, pady=(8, 5))
        
        filter_title = tk.Label(
            filter_header,
            text="🔍 Detection Filter",
            font=('Arial', 11, 'bold'),
            bg='#e8f4f8',
            fg='#2c3e50'
        )
        filter_title.pack(side=tk.LEFT)
        
        filter_frame = tk.Frame(filter_container, bg='#e8f4f8')
        filter_frame.pack(fill=tk.X, padx=10, pady=(0, 8))
        
        self.filter_var = tk.StringVar()
        filter_entry = tk.Entry(
            filter_frame,
            textvariable=self.filter_var,
            font=('Arial', 11),
            relief=tk.SOLID,
            borderwidth=2,
            bg='white',
            fg='#2c3e50'
        )
        filter_entry.pack(side=tk.LEFT, fill=tk.X, expand=True, ipady=5)
        filter_entry.bind('<KeyRelease>', self.on_filter_change)
        filter_entry.bind('<Return>', self.on_filter_enter)
        
        # Filter hint
        filter_hint = tk.Label(
            filter_container,
            text="Examples: 'red t-shirt', 'blue dress', 'black trousers'",
            font=('Arial', 9),
            bg='#e8f4f8',
            fg='#7f8c8d'
        )
        filter_hint.pack(pady=(0, 8))
        
        # Filter status label
        self.filter_status_label = tk.Label(
            filter_container,
            text="",
            font=('Arial', 9, 'italic'),
            bg='#e8f4f8',
            fg='#27ae60'
        )
        self.filter_status_label.pack(pady=(0, 8))
        
        # Description frame
        desc_label = tk.Label(
            right_panel,
            text="Script Description:",
            font=('Arial', 14, 'bold'),
            bg='white',
            fg='#2c3e50'
        )
        desc_label.pack(pady=(10, 5))
        
        self.desc_text = scrolledtext.ScrolledText(
            right_panel,
            height=8,
            font=('Arial', 12),
            bg='#ffffff',
            fg='#2c3e50',
            wrap=tk.WORD,
            relief=tk.SOLID,
            borderwidth=2,
            padx=10,
            pady=8
        )
        self.desc_text.pack(fill=tk.X, padx=10, pady=5)
        self.desc_text.config(state=tk.DISABLED)
        
        # Output frame
        output_label = tk.Label(
            right_panel,
            text="Output:",
            font=('Arial', 12, 'bold'),
            bg='white'
        )
        output_label.pack(pady=(10, 5))
        
        self.output_text = scrolledtext.ScrolledText(
            right_panel,
            height=15,
            font=('Courier', 9),
            bg='#1e1e1e',
            fg='#d4d4d4',
            wrap=tk.WORD,
            relief=tk.FLAT,
            borderwidth=1
        )
        self.output_text.pack(fill=tk.BOTH, expand=True, padx=10, pady=5)
    
    def setup_control_panel_tab(self, parent):
        """Setup the control panel tab."""
        # Main container
        main_container = tk.Frame(parent, bg='#f0f0f0')
        main_container.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)
        
        # Left panel - Control list
        left_panel = tk.Frame(main_container, bg='white', relief=tk.RAISED, borderwidth=2)
        left_panel.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=(0, 5))
        
        # Category selector
        category_label = tk.Label(
            left_panel,
            text="Select Category:",
            font=('Arial', 12, 'bold'),
            bg='white'
        )
        category_label.pack(pady=(10, 5))
        
        self.control_category_var = tk.StringVar(value="Quick Detection")
        control_category_combo = ttk.Combobox(
            left_panel,
            textvariable=self.control_category_var,
            values=list(self.control_panel_scripts.keys()),
            state='readonly',
            font=('Arial', 11),
            width=25
        )
        control_category_combo.pack(pady=5, padx=10)
        control_category_combo.bind('<<ComboboxSelected>>', self.on_control_category_change)
        
        # Control list with scrollbar
        list_frame = tk.Frame(left_panel, bg='white')
        list_frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)
        
        scrollbar = tk.Scrollbar(list_frame)
        scrollbar.pack(side=tk.RIGHT, fill=tk.Y)
        
        self.control_listbox = tk.Listbox(
            list_frame,
            font=('Arial', 11),
            selectmode=tk.SINGLE,
            yscrollcommand=scrollbar.set,
            bg='#fafafa',
            relief=tk.FLAT,
            borderwidth=1,
            selectbackground='#3498db',
            selectforeground='white'
        )
        self.control_listbox.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        self.control_listbox.bind('<<ListboxSelect>>', self.on_control_select)
        self.control_listbox.bind('<Double-Button-1>', self.run_selected_control_script)
        
        # Store last selected index to preserve selection when listbox loses focus
        self.control_last_selected_index = None
        
        scrollbar.config(command=self.control_listbox.yview)
        
        # SAM model selection (for SAM scripts)
        self.control_sam_model_frame = tk.Frame(left_panel, bg='white')
        self.control_sam_model_frame.pack(fill=tk.X, padx=10, pady=5)
        
        self.control_sam_model_label = tk.Label(
            self.control_sam_model_frame,
            text="SAM Model:",
            font=('Arial', 10, 'bold'),
            bg='white'
        )
        self.control_sam_model_label.pack(side=tk.LEFT, padx=5)
        
        self.control_sam_model_var = tk.StringVar(value="vit_b")
        self.control_sam_model_combo = ttk.Combobox(
            self.control_sam_model_frame,
            textvariable=self.control_sam_model_var,
            values=["vit_b", "vit_l", "vit_h"],
            state='readonly',
            font=('Arial', 10),
            width=15
        )
        self.control_sam_model_combo.pack(side=tk.LEFT, padx=5)
        self.control_sam_model_frame.pack_forget()  # Hide by default
        
        # Buttons frame
        button_frame = tk.Frame(left_panel, bg='white')
        button_frame.pack(fill=tk.X, padx=10, pady=10)
        
        run_button = tk.Button(
            button_frame,
            text="▶ Run Script",
            command=self.run_selected_control_script,
            font=('Arial', 11, 'bold'),
            bg='#27ae60',
            fg='white',
            relief=tk.FLAT,
            padx=20,
            pady=8,
            cursor='hand2'
        )
        run_button.pack(side=tk.LEFT, padx=5)
        
        stop_button = tk.Button(
            button_frame,
            text="⏹ Stop",
            command=self.stop_running_control_script,
            font=('Arial', 11, 'bold'),
            bg='#e74c3c',
            fg='white',
            relief=tk.FLAT,
            padx=20,
            pady=8,
            cursor='hand2'
        )
        stop_button.pack(side=tk.LEFT, padx=5)
        
        # Recording controls
        recording_frame = tk.Frame(left_panel, bg='white')
        recording_frame.pack(fill=tk.X, padx=10, pady=5)
        
        self.control_record_var = tk.BooleanVar(value=False)
        record_checkbox = tk.Checkbutton(
            recording_frame,
            text="🔴 Record Video",
            variable=self.control_record_var,
            font=('Arial', 10, 'bold'),
            bg='white',
            fg='#e74c3c',
            activebackground='white',
            activeforeground='#e74c3c'
        )
        record_checkbox.pack(side=tk.LEFT)
        
        self.control_record_status_label = tk.Label(
            recording_frame,
            text="",
            font=('Arial', 9),
            bg='white',
            fg='#7f8c8d'
        )
        self.control_record_status_label.pack(side=tk.LEFT, padx=10)
        
        # Right panel - Description and output
        right_panel = tk.Frame(main_container, bg='white', relief=tk.RAISED, borderwidth=2)
        right_panel.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True, padx=(5, 0))
        
        # Display mode selector for Segmentation with Colors (always visible)
        seg_display_container = tk.Frame(right_panel, bg='#ffe6e6', relief=tk.RAISED, borderwidth=2)
        seg_display_container.pack(fill=tk.X, padx=10, pady=(10, 5))
        
        seg_display_header = tk.Frame(seg_display_container, bg='#ffe6e6')
        seg_display_header.pack(fill=tk.X, padx=10, pady=(8, 5))
        
        seg_display_title = tk.Label(
            seg_display_header,
            text="🎨 Display Mode",
            font=('Arial', 11, 'bold'),
            bg='#ffe6e6',
            fg='#2c3e50'
        )
        seg_display_title.pack(side=tk.LEFT)
        
        seg_display_frame = tk.Frame(seg_display_container, bg='#ffe6e6')
        seg_display_frame.pack(fill=tk.X, padx=10, pady=(0, 8))
        
        tk.Label(
            seg_display_frame,
            text="Show:",
            font=('Arial', 9),
            bg='#ffe6e6',
            fg='#34495e'
        ).pack(side=tk.LEFT, padx=5)
        
        self.control_seg_display_var = tk.StringVar(value="box")
        seg_display_combo = ttk.Combobox(
            seg_display_frame,
            textvariable=self.control_seg_display_var,
            values=["box", "mask"],
            state='readonly',
            font=('Arial', 10),
            width=15
        )
        seg_display_combo.pack(side=tk.LEFT, padx=5)
        
        seg_display_hint = tk.Label(
            seg_display_frame,
            text="(box = bounding box, mask = segmentation mask)",
            font=('Arial', 8),
            bg='#ffe6e6',
            fg='#7f8c8d'
        )
        seg_display_hint.pack(side=tk.LEFT, padx=5)
        
        # Model selector for Segmentation with Colors
        model_frame = tk.Frame(seg_display_container, bg='#ffe6e6')
        model_frame.pack(fill=tk.X, padx=10, pady=(0, 8))
        
        tk.Label(
            model_frame,
            text="Model:",
            font=('Arial', 9),
            bg='#ffe6e6',
            fg='#34495e'
        ).pack(side=tk.LEFT, padx=5)
        
        self.control_seg_model_var = tk.StringVar(value="Seg_Models/yolo11x-seg.pt")
        self.control_seg_model_combo = ttk.Combobox(
            model_frame,
            textvariable=self.control_seg_model_var,
            values=[
                "Seg_Models/yolo11x-seg.pt", 
                "Seg_Models/yolov8x-seg.pt", 
                "Seg_Models/yolo11m-seg.pt", 
                "Seg_Models/yolo11l-seg.pt", 
                "Seg_Models/yolov8m-seg.pt", 
                "Seg_Models/yolov8l-seg.pt",
                "Seg_Models/modanet_segmentation3/weights/best.pt"  # Trained ModaNet model
            ],
            state='readonly',
            font=('Arial', 9),
            width=30
        )
        self.control_seg_model_combo.pack(side=tk.LEFT, padx=5)
        self.control_seg_model_combo.bind('<<ComboboxSelected>>', self.on_control_seg_model_change)
        
        # Display options checkboxes
        display_options_frame = tk.Frame(seg_display_container, bg='#ffe6e6')
        display_options_frame.pack(fill=tk.X, padx=10, pady=(0, 8))
        
        self.control_show_confidence_var = tk.BooleanVar(value=True)
        confidence_checkbox = tk.Checkbutton(
            display_options_frame,
            text="Show Confidence Score",
            variable=self.control_show_confidence_var,
            font=('Arial', 9),
            bg='#ffe6e6',
            fg='#34495e',
            activebackground='#ffe6e6',
            activeforeground='#34495e'
        )
        confidence_checkbox.pack(side=tk.LEFT, padx=5)
        
        self.control_show_color_var = tk.BooleanVar(value=True)
        color_checkbox = tk.Checkbutton(
            display_options_frame,
            text="Show Detected Color",
            variable=self.control_show_color_var,
            font=('Arial', 9),
            bg='#ffe6e6',
            fg='#34495e',
            activebackground='#ffe6e6',
            activeforeground='#34495e'
        )
        color_checkbox.pack(side=tk.LEFT, padx=5)
        
        self.control_red_mask_var = tk.BooleanVar(value=False)
        red_mask_checkbox = tk.Checkbutton(
            display_options_frame,
            text="Red Mask",
            variable=self.control_red_mask_var,
            font=('Arial', 9),
            bg='#ffe6e6',
            fg='#34495e',
            activebackground='#ffe6e6',
            activeforeground='#34495e'
        )
        red_mask_checkbox.pack(side=tk.LEFT, padx=5)
        
        # Filter Class selector - inside Display Mode, below confidence checkbox
        filter_class_frame = tk.Frame(seg_display_container, bg='#ffe6e6')
        filter_class_frame.pack(fill=tk.X, padx=10, pady=(0, 8))
        
        filter_class_label_frame = tk.Frame(filter_class_frame, bg='#ffe6e6')
        filter_class_label_frame.pack(fill=tk.X)
        
        tk.Label(
            filter_class_label_frame,
            text="Filter Class:",
            font=('Arial', 9, 'bold'),
            bg='#ffe6e6',
            fg='#34495e'
        ).pack(side=tk.LEFT, padx=5)
        
        # Enable/Disable checkbox
        self.control_enable_filter_class_var = tk.BooleanVar(value=False)
        enable_checkbox = tk.Checkbutton(
            filter_class_label_frame,
            text="Enable",
            variable=self.control_enable_filter_class_var,
            font=('Arial', 9),
            bg='#ffe6e6',
            fg='#34495e',
            activebackground='#ffe6e6',
            activeforeground='#34495e',
            command=lambda: self._update_filter_class_state()
        )
        enable_checkbox.pack(side=tk.RIGHT, padx=5)
        
        class_selection_frame = tk.Frame(filter_class_frame, bg='#ffe6e6')
        class_selection_frame.pack(fill=tk.X, pady=(5, 0))
        
        self.control_filter_class_var = tk.StringVar(value="")
        # Will be populated based on selected segmentation model
        self.control_filter_class_combo = ttk.Combobox(
            class_selection_frame,
            textvariable=self.control_filter_class_var,
            values=[],
            state='disabled',
            font=('Arial', 10),
            width=30
        )
        self.control_filter_class_combo.pack(side=tk.LEFT, padx=5, fill=tk.X, expand=True)
        
        # Store reference for show/hide
        self.control_seg_display_container = seg_display_container
        
        # Video quality controls - moved to right panel
        quality_container = tk.Frame(right_panel, bg='#e8f5e9', relief=tk.RAISED, borderwidth=2)
        quality_container.pack(fill=tk.X, padx=10, pady=(5, 5), after=seg_display_container)
        
        quality_header = tk.Frame(quality_container, bg='#e8f5e9')
        quality_header.pack(fill=tk.X, padx=10, pady=(8, 5))
        
        quality_title = tk.Label(
            quality_header,
            text="🎥 Video Quality",
            font=('Arial', 11, 'bold'),
            bg='#e8f5e9',
            fg='#2c3e50'
        )
        quality_title.pack(side=tk.LEFT)
        
        quality_frame = tk.Frame(quality_container, bg='#e8f5e9')
        quality_frame.pack(fill=tk.X, padx=10, pady=(0, 8))
        
        tk.Label(
            quality_frame,
            text="Quality:",
            font=('Arial', 9),
            bg='#e8f5e9',
            fg='#34495e'
        ).pack(side=tk.LEFT, padx=5)
        
        # Video quality options: "width x height @ fps FPS (description)"
        self.control_video_quality_var = tk.StringVar(value="640x480 @ 15 FPS (Fast)")
        video_quality_options = [
            "320x240 @ 15 FPS (Very Fast)",
            "640x480 @ 15 FPS (Fast)",
            "640x480 @ 30 FPS (Balanced)",
            "1280x720 @ 15 FPS (HD)",
            "1280x720 @ 30 FPS (HD Balanced)",
            "1920x1080 @ 30 FPS (Full HD)"
        ]
        
        self.control_video_quality_combo = ttk.Combobox(
            quality_frame,
            textvariable=self.control_video_quality_var,
            values=video_quality_options,
            state='readonly',
            font=('Arial', 10),
            width=30
        )
        self.control_video_quality_combo.pack(side=tk.LEFT, padx=5, fill=tk.X, expand=True)
        self.control_video_quality_combo.bind('<<ComboboxSelected>>', self.on_control_video_quality_change)
        
        # Initialize video quality variables (will be set by the handler)
        self.control_video_width_var = tk.StringVar(value="640")
        self.control_video_height_var = tk.StringVar(value="480")
        self.control_video_fps_var = tk.StringVar(value="15")
        
        # Camera index selector - moved to right panel
        camera_container = tk.Frame(right_panel, bg='#fff3e0', relief=tk.RAISED, borderwidth=2)
        camera_container.pack(fill=tk.X, padx=10, pady=(5, 5), after=quality_container)
        
        camera_header = tk.Frame(camera_container, bg='#fff3e0')
        camera_header.pack(fill=tk.X, padx=10, pady=(8, 5))
        
        camera_title = tk.Label(
            camera_header,
            text="📹 Camera Index",
            font=('Arial', 11, 'bold'),
            bg='#fff3e0',
            fg='#2c3e50'
        )
        camera_title.pack(side=tk.LEFT)
        
        camera_frame = tk.Frame(camera_container, bg='#fff3e0')
        camera_frame.pack(fill=tk.X, padx=10, pady=(0, 8))
        
        tk.Label(
            camera_frame,
            text="Index:",
            font=('Arial', 9),
            bg='#fff3e0',
            fg='#34495e'
        ).pack(side=tk.LEFT, padx=5)
        
        self.control_camera_index_var = tk.StringVar(value="0")
        camera_entry = tk.Entry(
            camera_frame,
            textvariable=self.control_camera_index_var,
            width=10,
            font=('Arial', 10),
            justify=tk.CENTER
        )
        camera_entry.pack(side=tk.LEFT, padx=5)
        
        camera_hint = tk.Label(
            camera_frame,
            text="(0, 1, 2, etc.)",
            font=('Arial', 8),
            bg='#fff3e0',
            fg='#7f8c8d'
        )
        camera_hint.pack(side=tk.LEFT, padx=5)
        
        # Frame optimization controls - for QR/DataMatrix detection
        optimization_container = tk.Frame(right_panel, bg='#e3f2fd', relief=tk.RAISED, borderwidth=2)
        optimization_container.pack(fill=tk.X, padx=10, pady=(5, 5), after=camera_container)
        
        optimization_header = tk.Frame(optimization_container, bg='#e3f2fd')
        optimization_header.pack(fill=tk.X, padx=10, pady=(8, 5))
        
        optimization_title = tk.Label(
            optimization_header,
            text="⚙️ Frame Optimization",
            font=('Arial', 11, 'bold'),
            bg='#e3f2fd',
            fg='#2c3e50'
        )
        optimization_title.pack(side=tk.LEFT)
        
        optimization_frame = tk.Frame(optimization_container, bg='#e3f2fd')
        optimization_frame.pack(fill=tk.X, padx=10, pady=(0, 8))
        
        # Frame Stabilization checkbox
        self.control_frame_stabilization_var = tk.BooleanVar(value=False)
        stabilization_checkbox = tk.Checkbutton(
            optimization_frame,
            text="Frame Stabilization",
            variable=self.control_frame_stabilization_var,
            font=('Arial', 9),
            bg='#e3f2fd',
            fg='#34495e',
            activebackground='#e3f2fd',
            activeforeground='#34495e'
        )
        stabilization_checkbox.pack(side=tk.LEFT, padx=5)
        
        # Frame Enhancement checkbox
        self.control_frame_enhancement_var = tk.BooleanVar(value=False)
        enhancement_checkbox = tk.Checkbutton(
            optimization_frame,
            text="Frame Enhancement",
            variable=self.control_frame_enhancement_var,
            font=('Arial', 9),
            bg='#e3f2fd',
            fg='#34495e',
            activebackground='#e3f2fd',
            activeforeground='#34495e'
        )
        enhancement_checkbox.pack(side=tk.LEFT, padx=5)
        
        # Upscale factor
        upscale_frame = tk.Frame(optimization_container, bg='#e3f2fd')
        upscale_frame.pack(fill=tk.X, padx=10, pady=(0, 8))
        
        tk.Label(
            upscale_frame,
            text="Upscale Factor:",
            font=('Arial', 9),
            bg='#e3f2fd',
            fg='#34495e'
        ).pack(side=tk.LEFT, padx=5)
        
        self.control_frame_upscale_var = tk.StringVar(value="1.0")
        upscale_entry = tk.Entry(
            upscale_frame,
            textvariable=self.control_frame_upscale_var,
            width=8,
            font=('Arial', 10),
            justify=tk.CENTER
        )
        upscale_entry.pack(side=tk.LEFT, padx=5)
        
        tk.Label(
            upscale_frame,
            text="(1.0 = no upscale, 1.5 = 50% larger)",
            font=('Arial', 8),
            bg='#e3f2fd',
            fg='#7f8c8d'
        ).pack(side=tk.LEFT, padx=5)
        
        # Description frame
        desc_label = tk.Label(
            right_panel,
            text="Script Description:",
            font=('Arial', 14, 'bold'),
            bg='white',
            fg='#2c3e50'
        )
        desc_label.pack(pady=(10, 5))
        
        self.control_desc_text = scrolledtext.ScrolledText(
            right_panel,
            height=4,
            font=('Arial', 11),
            bg='#ffffff',
            fg='#2c3e50',
            wrap=tk.WORD,
            relief=tk.SOLID,
            borderwidth=2,
            padx=10,
            pady=8
        )
        self.control_desc_text.pack(fill=tk.X, padx=10, pady=5)
        self.control_desc_text.config(state=tk.DISABLED)
        
        # Output frame
        output_label = tk.Label(
            right_panel,
            text="Output:",
            font=('Arial', 12, 'bold'),
            bg='white'
        )
        output_label.pack(pady=(10, 5))
        
        self.control_output_text = scrolledtext.ScrolledText(
            right_panel,
            height=45,
            font=('Courier', 12),
            bg='#1e1e1e',
            fg='#d4d4d4',
            wrap=tk.WORD,
            relief=tk.FLAT,
            borderwidth=1
        )
        self.control_output_text.pack(fill=tk.BOTH, expand=True, padx=10, pady=5)
        
        # Initialize control panel
        self.update_control_list()
        
        # Initialize video quality variables based on default selection
        self.on_control_video_quality_change()
        
        # Initialize filter class based on default segmentation model
        # This will populate the filter class dropdown when the panel is first shown
        seg_model = self.control_seg_model_var.get().strip()
        if seg_model:
            # Try to get the full path if it's a relative path
            seg_model_path = Path(seg_model)
            if not seg_model_path.is_absolute():
                # Check if it exists in project root first
                potential_path = PROJECT_ROOT / seg_model
                if potential_path.exists():
                    seg_model_path = potential_path
                else:
                    # If not found locally, use the model name directly
                    # Ultralytics will download it if needed
                    seg_model_path = seg_model
            else:
                seg_model_path = seg_model_path
            
            # Try to get classes - get_model_classes will handle model loading/downloading
            classes = self.get_model_classes(str(seg_model_path))
            if classes:
                self._update_filter_class_dropdown(classes, str(seg_model_path))
    
    def setup_model_tab(self, parent):
        """Setup the model manager tab."""
        # Top frame - Model list
        top_frame = tk.Frame(parent, bg='white', relief=tk.RAISED, borderwidth=2)
        top_frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)
        
        # Header with refresh button
        header_frame = tk.Frame(top_frame, bg='white')
        header_frame.pack(fill=tk.X, padx=10, pady=10)
        
        tk.Label(
            header_frame,
            text="Available Models:",
            font=('Arial', 14, 'bold'),
            bg='white'
        ).pack(side=tk.LEFT)
        
        refresh_btn = tk.Button(
            header_frame,
            text="🔄 Refresh",
            command=self.refresh_models,
            font=('Arial', 10),
            bg='#3498db',
            fg='white',
            relief=tk.FLAT,
            padx=10,
            pady=5
        )
        refresh_btn.pack(side=tk.RIGHT)
        
        # Model tree view
        tree_frame = tk.Frame(top_frame, bg='white')
        tree_frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)
        
        # Scrollbars
        v_scrollbar = ttk.Scrollbar(tree_frame, orient=tk.VERTICAL)
        v_scrollbar.pack(side=tk.RIGHT, fill=tk.Y)
        
        h_scrollbar = ttk.Scrollbar(tree_frame, orient=tk.HORIZONTAL)
        h_scrollbar.pack(side=tk.BOTTOM, fill=tk.X)
        
        # Treeview
        self.model_tree = ttk.Treeview(
            tree_frame,
            columns=("Type", "Size", "Modified", "Path"),
            show="tree headings",
            yscrollcommand=v_scrollbar.set,
            xscrollcommand=h_scrollbar.set
        )
        
        self.model_tree.heading("#0", text="Model Name")
        self.model_tree.heading("Type", text="Type")
        self.model_tree.heading("Size", text="Size (MB)")
        self.model_tree.heading("Modified", text="Modified")
        self.model_tree.heading("Path", text="Path")
        
        self.model_tree.column("#0", width=200)
        self.model_tree.column("Type", width=100)
        self.model_tree.column("Size", width=80)
        self.model_tree.column("Modified", width=150)
        self.model_tree.column("Path", width=400)
        
        self.model_tree.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        v_scrollbar.config(command=self.model_tree.yview)
        h_scrollbar.config(command=self.model_tree.xview)
        
        # Bottom frame - Model assignments
        bottom_frame = tk.Frame(parent, bg='white', relief=tk.RAISED, borderwidth=2)
        bottom_frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)
        
        tk.Label(
            bottom_frame,
            text="Model Assignments:",
            font=('Arial', 14, 'bold'),
            bg='white'
        ).pack(pady=10)
        
        # Assignment tree
        assign_frame = tk.Frame(bottom_frame, bg='white')
        assign_frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)
        
        assign_v_scrollbar = ttk.Scrollbar(assign_frame, orient=tk.VERTICAL)
        assign_v_scrollbar.pack(side=tk.RIGHT, fill=tk.Y)
        
        self.assign_tree = ttk.Treeview(
            assign_frame,
            columns=("Current Model", "Model Path"),
            show="tree headings",
            yscrollcommand=assign_v_scrollbar.set
        )
        
        self.assign_tree.heading("#0", text="Script")
        self.assign_tree.heading("Current Model", text="Current Model")
        self.assign_tree.heading("Model Path", text="Model Path")
        
        self.assign_tree.column("#0", width=250)
        self.assign_tree.column("Current Model", width=200)
        self.assign_tree.column("Model Path", width=500)
        
        self.assign_tree.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        assign_v_scrollbar.config(command=self.assign_tree.yview)
        
        self.assign_tree.bind('<Double-Button-1>', self.edit_model_assignment)
        
        # Buttons for assignments
        assign_btn_frame = tk.Frame(bottom_frame, bg='white')
        assign_btn_frame.pack(pady=10)
        
        tk.Button(
            assign_btn_frame,
            text="Edit Assignment",
            command=self.edit_model_assignment,
            font=('Arial', 10),
            bg='#3498db',
            fg='white',
            relief=tk.FLAT,
            padx=15,
            pady=5
        ).pack(side=tk.LEFT, padx=5)
        
        tk.Button(
            assign_btn_frame,
            text="Save All",
            command=self.save_config,
            font=('Arial', 10),
            bg='#27ae60',
            fg='white',
            relief=tk.FLAT,
            padx=15,
            pady=5
        ).pack(side=tk.LEFT, padx=5)
        
        # Populate model tree and assignments
        self.refresh_models()
        self.update_assignments()
    
    def refresh_models(self):
        """Refresh the model list."""
        self.model_manager.scan_models()
        
        # Clear tree
        for item in self.model_tree.get_children():
            self.model_tree.delete(item)
        
        # Group by type
        by_type = {}
        for path, info in self.model_manager.models.items():
            model_type = info["type"]
            if model_type not in by_type:
                by_type[model_type] = []
            by_type[model_type].append((path, info))
        
        # Add to tree
        for model_type in sorted(by_type.keys()):
            type_node = self.model_tree.insert("", tk.END, text=f"{model_type.upper()}", open=True)
            for path, info in sorted(by_type[model_type], key=lambda x: x[1]["name"]):
                self.model_tree.insert(
                    type_node,
                    tk.END,
                    text=info["name"],
                    values=(
                        info["type"],
                        info["size_mb"],
                        info["modified"],
                        info["path"]
                    ),
                    tags=(path,)
                )
        
        if hasattr(self, 'status_label'):
            self.status_label.config(text=f"Found {len(self.model_manager.models)} models")
    
    def update_assignments(self):
        """Update the model assignment tree."""
        # Clear tree
        for item in self.assign_tree.get_children():
            self.assign_tree.delete(item)
        
        # Add assignments for all detection scripts
        assignments = self.config.get("model_assignments", {})
        
        for category, script_list in self.scripts.items():
            for script in script_list:
                if script.get("requires_model", False):
                    script_key = f"{category}::{script['file']}"
                    assigned_model = assignments.get(script_key, script.get("default_model"))
                    
                    # Handle None or empty values
                    if not assigned_model:
                        assigned_model = "Not set"
                    
                    # Get full path if it's a relative path
                    if assigned_model and assigned_model != "Not set":
                        model_path = Path(assigned_model)
                        if not model_path.is_absolute():
                            model_path = PROJECT_ROOT / model_path
                        if model_path.exists():
                            assigned_model = str(model_path)
                        else:
                            assigned_model = f"{assigned_model} (not found)"
                    
                    # Extract model name for display
                    if assigned_model != "Not set" and "/" in assigned_model:
                        model_display_name = assigned_model.split("/")[-1]
                    else:
                        model_display_name = assigned_model
                    
                    self.assign_tree.insert(
                        "",
                        tk.END,
                        text=script["name"],
                        values=(model_display_name, assigned_model),
                        tags=(script_key,)
                    )
    
    def edit_model_assignment(self, event=None):
        """Edit model assignment for selected script."""
        selection = self.assign_tree.selection()
        if not selection:
            messagebox.showinfo("No Selection", "Please select a script to assign a model.")
            return
        
        item = self.assign_tree.item(selection[0])
        script_key = item["tags"][0] if item["tags"] else None
        
        if not script_key:
            return
        
        # Get available models
        models = list(self.model_manager.models.keys())
        if not models:
            messagebox.showwarning("No Models", "No models found. Please refresh the model list.")
            return
        
        # Create selection dialog
        dialog = tk.Toplevel(self.root)
        dialog.title("Select Model")
        dialog.geometry("600x400")
        dialog.transient(self.root)
        dialog.grab_set()
        
        tk.Label(
            dialog,
            text=f"Select model for: {item['text']}",
            font=('Arial', 12, 'bold')
        ).pack(pady=10)
        
        # Model list
        list_frame = tk.Frame(dialog)
        list_frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)
        
        scrollbar = tk.Scrollbar(list_frame)
        scrollbar.pack(side=tk.RIGHT, fill=tk.Y)
        
        model_listbox = tk.Listbox(list_frame, yscrollcommand=scrollbar.set, font=('Arial', 10))
        model_listbox.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        scrollbar.config(command=model_listbox.yview)
        
        for model_path in sorted(models):
            model_info = self.model_manager.models[model_path]
            display = f"{model_info['name']} ({model_info['type']}) - {model_info['size_mb']} MB"
            model_listbox.insert(tk.END, display)
        
        selected_model = [None]
        
        def on_select():
            selection = model_listbox.curselection()
            if selection:
                idx = selection[0]
                selected_model[0] = sorted(models)[idx]
                dialog.destroy()
        
        def on_cancel():
            dialog.destroy()
        
        model_listbox.bind('<Double-Button-1>', lambda e: on_select())
        
        # Buttons
        btn_frame = tk.Frame(dialog)
        btn_frame.pack(pady=10)
        
        tk.Button(btn_frame, text="Select", command=on_select, bg='#27ae60', fg='white', padx=20).pack(side=tk.LEFT, padx=5)
        tk.Button(btn_frame, text="Cancel", command=on_cancel, bg='#95a5a6', fg='white', padx=20).pack(side=tk.LEFT, padx=5)
        
        dialog.wait_window()
        
        if selected_model[0]:
            if "model_assignments" not in self.config:
                self.config["model_assignments"] = {}
            self.config["model_assignments"][script_key] = selected_model[0]
            self.save_config()
            self.update_assignments()
            self.update_model_combo()
    
    def update_script_list(self):
        """Update the script listbox with scripts from current category."""
        self.script_listbox.delete(0, tk.END)
        category = self.category_var.get()
        self.current_category = category
        
        for idx, script in enumerate(self.scripts[category]):
            display_name = f"{script['icon']} {script['name']}"
            item_index = self.script_listbox.insert(tk.END, display_name)
            
            # Highlight if this script is running
            if script['file'] == self.running_script_file:
                # For Listbox, we use itemconfig directly (no tags)
                self.script_listbox.itemconfig(item_index, bg='#2ecc71', fg='white')
                self.running_script_index = idx
        
        # Disable selection if a script is running (except the running one)
        if self.running_script_file:
            self.update_listbox_selection_state()
        
        self.update_model_combo()
    
    def update_listbox_selection_state(self):
        """Enable/disable listbox selection based on running state."""
        if self.running_script_file:
            # Only allow selecting the running script
            # We'll handle this in the selection handler instead
            pass
        else:
            # Re-enable normal selection
            self.script_listbox.config(state=tk.NORMAL)
    
    def update_model_combo(self):
        """Update model combo box for selected script."""
        selection = self.script_listbox.curselection()
        if not selection:
            self.model_combo['values'] = []
            self.model_combo.set("")
            self.sam_model_frame.pack_forget()
            return
        
        idx = selection[0]
        category = self.category_var.get()
        script = self.scripts[category][idx]
        
        # Show/hide SAM model selection
        if script.get("model_type") == "sam" or script.get("sam_model_type"):
            self.sam_model_frame.pack(fill=tk.X, padx=10, pady=5)
            sam_type = script.get("sam_model_type", "vit_b")
            self.sam_model_var.set(sam_type)
        else:
            self.sam_model_frame.pack_forget()
        
        if not script.get("requires_model", False):
            self.model_combo['values'] = []
            self.model_combo.set("N/A")
            return
        
        # Get available models
        model_type = script.get("model_type")
        if model_type == "sam":
            # For SAM interactive, we don't need YOLO models, but show message
            self.model_combo['values'] = ["SAM Model (configured below)"]
            self.model_combo.set("SAM Model (configured below)")
            return
        
        if model_type:
            available_models = self.model_manager.get_models_by_type(model_type)
        else:
            available_models = self.model_manager.models
        
        # Get assigned model
        script_key = f"{category}::{script['file']}"
        assignments = self.config.get("model_assignments", {})
        assigned_model = assignments.get(script_key, script.get("default_model"))
        
        # Build combo values
        model_list = []
        selected_idx = 0
        for i, (path, info) in enumerate(sorted(available_models.items(), key=lambda x: x[1]["name"])):
            display = f"{info['name']} ({info['type']})"
            model_list.append(display)
            if assigned_model and (path == assigned_model or info['name'] in assigned_model):
                selected_idx = i
        
        self.model_combo['values'] = model_list
        
        if model_list:
            if assigned_model:
                # Try to find the assigned model
                for path, info in sorted(available_models.items(), key=lambda x: x[1]["name"]):
                    if path == assigned_model or info['name'] in assigned_model:
                        self.model_combo.set(f"{info['name']} ({info['type']})")
                        break
                else:
                    self.model_combo.current(0)
            else:
                self.model_combo.current(0)
        else:
            self.model_combo.set("No models available")
    
    def on_category_change(self, event=None):
        """Handle category selection change."""
        self.update_script_list()
        self.desc_text.config(state=tk.NORMAL)
        self.desc_text.delete(1.0, tk.END)
        self.desc_text.config(state=tk.DISABLED)
    
    def on_script_select(self, event=None):
        """Handle script selection in listbox."""
        selection = self.script_listbox.curselection()
        if not selection:
            return
        
        idx = selection[0]
        category = self.category_var.get()
        script = self.scripts[category][idx]
        
        # Prevent selecting other scripts when one is running
        if self.running_script_file and script['file'] != self.running_script_file:
            # Revert selection to running script
            if self.running_script_index is not None:
                self.script_listbox.selection_clear(0, tk.END)
                self.script_listbox.selection_set(self.running_script_index)
                self.script_listbox.see(self.running_script_index)
                self.script_listbox.activate(self.running_script_index)
                # Update description to show running script
                running_script = self.scripts[category][self.running_script_index]
                script = running_script
                idx = self.running_script_index
            else:
                return
        
        # Update description with better formatting
        self.desc_text.config(state=tk.NORMAL)
        self.desc_text.delete(1.0, tk.END)
        
        # Configure text tags for better formatting
        self.desc_text.tag_config("title", font=('Arial', 14, 'bold'), foreground='#2c3e50')
        self.desc_text.tag_config("label", font=('Arial', 11, 'bold'), foreground='#34495e')
        self.desc_text.tag_config("value", font=('Arial', 12), foreground='#2c3e50')
        self.desc_text.tag_config("description", font=('Arial', 12), foreground='#34495e')
        self.desc_text.tag_config("status", font=('Arial', 12, 'bold'), foreground='#27ae60')
        
        # Insert formatted text
        self.desc_text.insert(tk.END, script['name'], "title")
        self.desc_text.insert(tk.END, "\n\n")
        self.desc_text.insert(tk.END, "File: ", "label")
        self.desc_text.insert(tk.END, f"{script['file']}\n\n", "value")
        self.desc_text.insert(tk.END, "Description: ", "label")
        self.desc_text.insert(tk.END, f"{script['description']}\n\n", "description")
        self.desc_text.insert(tk.END, "Category: ", "label")
        self.desc_text.insert(tk.END, f"{category}", "value")
        
        if script.get("requires_model"):
            script_key = f"{category}::{script['file']}"
            assignments = self.config.get("model_assignments", {})
            assigned_model = assignments.get(script_key, script.get("default_model", "Not set"))
            self.desc_text.insert(tk.END, "\n\n")
            self.desc_text.insert(tk.END, "Model: ", "label")
            self.desc_text.insert(tk.END, f"{assigned_model}", "value")
        
        # Add running status
        if script['file'] == self.running_script_file:
            self.desc_text.insert(tk.END, "\n\n")
            self.desc_text.insert(tk.END, "🟢 STATUS: RUNNING", "status")
        
        self.desc_text.config(state=tk.DISABLED)
        
        if script['file'] == self.running_script_file:
            self.status_label.config(text=f"🟢 Running: {script['name']}")
        else:
            self.status_label.config(text=f"Selected: {script['name']}")
        self.update_model_combo()
    
    def on_model_change(self, event=None):
        """Handle model selection change."""
        selection = self.script_listbox.curselection()
        if not selection:
            return
        
        idx = selection[0]
        category = self.category_var.get()
        script = self.scripts[category][idx]
        
        selected_model_display = self.model_var.get()
        if not selected_model_display or selected_model_display == "N/A":
            return
        
        # Find the model path
        model_type = script.get("model_type")
        if model_type:
            available_models = self.model_manager.get_models_by_type(model_type)
        else:
            available_models = self.model_manager.models
        
        for path, info in available_models.items():
            display = f"{info['name']} ({info['type']})"
            if display == selected_model_display:
                # Save assignment
                script_key = f"{category}::{script['file']}"
                if "model_assignments" not in self.config:
                    self.config["model_assignments"] = {}
                self.config["model_assignments"][script_key] = path
                self.save_config()
                self.update_assignments()
                self.status_label.config(text=f"Model assigned: {info['name']}")
                break
    
    def on_filter_change(self, event=None):
        """Handle filter text change."""
        filter_text = self.filter_var.get().strip()
        if filter_text:
            # Parse and show what the filter will do
            try:
                from filter_text_parser import get_filter_info, GARMENT_CLASS_MAPPINGS, COCO_CLASS_MAPPINGS
                # Try garment mappings first (most common use case)
                filter_info = get_filter_info(filter_text, GARMENT_CLASS_MAPPINGS)
                if not filter_info['color'] and not filter_info['class']:
                    # Try COCO mappings
                    filter_info = get_filter_info(filter_text, COCO_CLASS_MAPPINGS)
                
                status_text = f"Will filter: {filter_info['description']}"
                self.filter_status_label.config(text=status_text, fg='#27ae60')
            except:
                self.filter_status_label.config(text=f"Filter: {filter_text}", fg='#e74c3c')
            self.status_label.config(text=f"Filter: {filter_text}")
        else:
            self.filter_status_label.config(text="No filter - showing all detections", fg='#7f8c8d')
            self.status_label.config(text="Ready")
    
    def on_filter_enter(self, event=None):
        """Handle Enter key in filter field - apply filter to running script if possible."""
        filter_text = self.filter_var.get().strip()
        if filter_text:
            # Check if a detection script is running
            selection = self.script_listbox.curselection()
            if selection:
                idx = selection[0]
                category = self.category_var.get()
                script = self.scripts[category][idx]
                script_file = script['file']
                
                if script_file in self.running_processes:
                    # Note: We can't dynamically update environment variables of running processes
                    # So we'll just show a message
                    self.filter_status_label.config(
                        text="⚠ Filter will apply on next script run. Restart script to apply.",
                        fg='#f39c12'
                    )
    
    def get_selected_script(self):
        """Get the currently selected script info."""
        selection = self.script_listbox.curselection()
        if not selection:
            messagebox.showwarning("No Selection", "Please select a script to run.")
            return None
        
        idx = selection[0]
        category = self.category_var.get()
        script = self.scripts[category][idx]
        return script
    
    def run_selected_script(self, event=None):
        """Run the selected script."""
        script = self.get_selected_script()
        if not script:
            return
        
        # Get the index of the selected script
        selection = self.script_listbox.curselection()
        idx = selection[0] if selection else None

        cmd = _command_for_script(script)
        if cmd is None:
            messagebox.showerror(
                "File Not Found",
                f"Script not found: {script['file']}\n(Install the package: pip install -e .)"
            )
            return

        # Get assigned model if required
        env_vars = {}
        if script.get("requires_model"):
            script_key = f"{self.category_var.get()}::{script['file']}"
            assignments = self.config.get("model_assignments", {})
            assigned_model = assignments.get(script_key, script.get("default_model"))
            
            # Handle SAM model type
            if script.get("model_type") == "sam" or script.get("sam_model_type"):
                sam_model_type = self.sam_model_var.get()
                env_vars["SAM_MODEL_TYPE"] = sam_model_type
                self.log_output(f"Using SAM model: {sam_model_type}\n")
                # SAM interactive doesn't need YOLO model
                if script.get("model_type") != "sam":
                    # YOLO+SAM hybrid needs both
                    if assigned_model:
                        env_vars["YOLO_MODEL_PATH"] = assigned_model
                        self.log_output(f"Using YOLO model: {assigned_model}\n")
            elif assigned_model:
                env_vars["YOLO_MODEL_PATH"] = assigned_model
                self.log_output(f"Using model: {assigned_model}\n")
        
        # Check if recording is enabled (only for detection scripts)
        if script.get("requires_model") and self.record_var.get():
            # Create recordings directory
            recordings_dir = PROJECT_ROOT / "recordings"
            recordings_dir.mkdir(exist_ok=True)
            
            # Generate filename with timestamp
            from datetime import datetime
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            script_name = script['file'].replace('.py', '').replace('/', '_')
            # Use .mp4 extension for Teams compatibility
            video_filename = f"{script_name}_{timestamp}.mp4"
            video_path = recordings_dir / video_filename
            
            env_vars["RECORD_VIDEO"] = "1"
            env_vars["RECORD_VIDEO_PATH"] = str(video_path)
            self.log_output(f"Recording enabled: {video_path}\n")
            self.record_status_label.config(text=f"Recording to: {video_filename}", fg='#e74c3c')
        else:
            self.record_status_label.config(text="", fg='#7f8c8d')
        
        # Add filter text if provided (for detection scripts or SAM3)
        filter_text = self.filter_var.get().strip()
        # Pass FILTER_TEXT for scripts that use it (detection scripts or SAM3)
        script_file = script.get("file", "").lower()
        script_name = script.get("name", "").lower()
        if filter_text and (script.get("requires_model") or "sam3" in script_file or "sam" in script_name or "sam3" in script_name):
            env_vars["FILTER_TEXT"] = filter_text
            self.log_output(f"Filter: {filter_text}\n")
        
        # Add video quality settings - apply to ALL scripts
        try:
            video_width = self.video_width_var.get().strip()
            video_height = self.video_height_var.get().strip()
            video_fps = self.video_fps_var.get().strip()
            
            # Validate and set defaults if invalid
            try:
                width_val = int(video_width)
                if width_val < 320 or width_val > 1920:
                    width_val = 640
                    self.video_width_var.set("640")
            except:
                width_val = 640
                self.video_width_var.set("640")
            
            try:
                height_val = int(video_height)
                if height_val < 240 or height_val > 1080:
                    height_val = 480
                    self.video_height_var.set("480")
            except:
                height_val = 480
                self.video_height_var.set("480")
            
            try:
                fps_val = int(video_fps)
                if fps_val < 5 or fps_val > 60:
                    fps_val = 15
                    self.video_fps_var.set("15")
            except:
                fps_val = 15
                self.video_fps_var.set("15")
            
            env_vars["VIDEO_WIDTH"] = str(width_val)
            env_vars["VIDEO_HEIGHT"] = str(height_val)
            env_vars["VIDEO_FPS"] = str(fps_val)
            self.log_output(f"Video quality: {width_val}x{height_val} @ {fps_val} FPS\n")
        except Exception as e:
            # If there's an error, use defaults
            env_vars["VIDEO_WIDTH"] = "640"
            env_vars["VIDEO_HEIGHT"] = "480"
            env_vars["VIDEO_FPS"] = "15"
            self.log_output(f"Using default video quality: 640x480 @ 15 FPS\n")
        
        # Check if already running
        if script['file'] in self.running_processes:
            response = messagebox.askyesno(
                "Script Already Running",
                f"{script['name']} is already running.\n\n"
                "Do you want to stop it and start a new instance?"
            )
            if response:
                self.stop_script(script['file'])
            else:
                return
        
        # Log to output
        self.log_output(f"Starting: {script['name']}\n")
        self.log_output(f"File: {script['file']}\n")
        if env_vars:
            self.log_output(f"Model: {env_vars.get('YOLO_MODEL_PATH', 'N/A')}\n")
        if env_vars.get('FILTER_TEXT'):
            self.log_output(f"Filter: {env_vars.get('FILTER_TEXT')}\n")
        self.log_output("-" * 50 + "\n")
        
        try:
            # Determine if it's a Python file
            if script['file'].endswith('.py') or not script['file'].endswith('.sh'):
                process = subprocess.Popen(
                    cmd,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    text=True,
                    bufsize=1,
                    universal_newlines=True,
                    env={**os.environ, **env_vars}
                )
            else:
                sh_path = PROJECT_ROOT / script['file']
                process = subprocess.Popen(
                    ['bash', str(sh_path)],
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    text=True,
                    bufsize=1,
                    universal_newlines=True,
                    env={**os.environ, **env_vars}
                )
            
            self.running_processes[script['file']] = process
            self.running_script_file = script['file']
            # Get index from current selection if not provided
            if idx is None:
                selection = self.script_listbox.curselection()
                idx = selection[0] if selection else None
            self.running_script_index = idx
            self.status_label.config(text=f"🟢 Running: {script['name']}")
            
            # Highlight the running script in the listbox
            if idx is not None:
                self.highlight_running_script()
            
            # Start thread to read output
            import threading
            thread = threading.Thread(
                target=self.read_process_output,
                args=(process, script['file']),
                daemon=True
            )
            thread.start()
            
        except Exception as e:
            self.log_output(f"Error: {str(e)}\n")
            messagebox.showerror("Error", f"Failed to start script:\n{str(e)}")
    
    def read_process_output(self, process, script_file):
        """Read output from running process."""
        try:
            for line in iter(process.stdout.readline, ''):
                if line:
                    self.log_output(line)
            
            process.wait()
            
            if process.returncode == 0:
                self.log_output(f"\n✓ Process completed successfully.\n")
            else:
                self.log_output(f"\n✗ Process exited with code {process.returncode}.\n")
            
            # Remove from running processes
            if script_file in self.running_processes:
                del self.running_processes[script_file]
            
            # Clear running script state
            if script_file == self.running_script_file:
                self.running_script_file = None
                self.running_script_index = None
                self.unhighlight_running_script()
            
            self.status_label.config(text="Ready")
            self.root.after(0, lambda: self.record_status_label.config(text="", fg='#7f8c8d'))
            
        except Exception as e:
            self.log_output(f"Error reading output: {str(e)}\n")
    
    def highlight_running_script(self):
        """Highlight the currently running script in the listbox."""
        if self.running_script_index is not None:
            # Reset all items to default colors first
            for i in range(self.script_listbox.size()):
                self.script_listbox.itemconfig(i, bg='#fafafa', fg='black')
            
            # Apply green highlighting to the running script
            self.script_listbox.itemconfig(
                self.running_script_index, 
                bg='#2ecc71', 
                fg='white'
            )
            
            # Ensure it's visible and selected
            self.script_listbox.selection_clear(0, tk.END)
            self.script_listbox.selection_set(self.running_script_index)
            self.script_listbox.see(self.running_script_index)
            self.script_listbox.activate(self.running_script_index)
            
            # Update description
            self.on_script_select()
    
    def unhighlight_running_script(self):
        """Remove highlighting from the running script."""
        if self.running_script_index is not None:
            # Reset to default colors
            self.script_listbox.itemconfig(
                self.running_script_index, 
                bg='#fafafa', 
                fg='black'
            )
            self.script_listbox.selection_clear(0, tk.END)
            self.running_script_index = None
    
    def log_output(self, text):
        """Add text to output window (thread-safe)."""
        self.root.after(0, self._append_output, text)
    
    def _append_output(self, text):
        """Append text to output (called from main thread)."""
        self.output_text.insert(tk.END, text)
        self.output_text.see(tk.END)
    
    def stop_running_script(self):
        """Stop the currently selected running script."""
        script = self.get_selected_script()
        if not script:
            return
        
        if script['file'] not in self.running_processes:
            messagebox.showinfo("Not Running", f"{script['name']} is not currently running.")
            return
        
        self.stop_script(script['file'])
    
    def stop_script(self, script_file):
        """Stop a running script."""
        if script_file not in self.running_processes:
            return
        
        process = self.running_processes[script_file]
        
        try:
            process.terminate()
            # Wait a bit, then kill if still running
            try:
                process.wait(timeout=2)
            except subprocess.TimeoutExpired:
                process.kill()
            
            self.log_output(f"\n⚠ Process terminated.\n")
            del self.running_processes[script_file]
            
            # Clear running script state
            if script_file == self.running_script_file:
                self.running_script_file = None
                old_index = self.running_script_index
                self.running_script_index = None
                self.unhighlight_running_script()
            
            self.status_label.config(text="Ready")
            self.record_status_label.config(text="", fg='#7f8c8d')
            
        except Exception as e:
            self.log_output(f"Error stopping process: {str(e)}\n")
    
    # Control Panel methods
    def get_model_assignment_for_file(self, script_file):
        """Get model assignment for a script file, checking across all categories."""
        assignments = self.config.get("model_assignments", {})
        
        # First check Control Panel categories
        for category in self.control_panel_scripts.keys():
            script_key = f"{category}::{script_file}"
            if script_key in assignments:
                return assignments[script_key]
        
        # Then check original Scripts categories
        for category in self.scripts.keys():
            script_key = f"{category}::{script_file}"
            if script_key in assignments:
                return assignments[script_key]
        
        return None
    
    def update_control_list(self):
        """Update the control panel listbox with scripts from current category."""
        if not hasattr(self, 'control_listbox'):
            return
        self.control_listbox.delete(0, tk.END)
        category = self.control_category_var.get()
        
        if category in self.control_panel_scripts:
            for idx, script in enumerate(self.control_panel_scripts[category]):
                display_name = f"{script['icon']} {script['name']}"
                self.control_listbox.insert(tk.END, display_name)
    
    def on_control_category_change(self, event=None):
        """Handle category selection change in control panel."""
        self.update_control_list()
        # Keep all boxes visible - no need to hide them when changing categories
        self.control_desc_text.config(state=tk.NORMAL)
        self.control_desc_text.delete(1.0, tk.END)
        self.control_desc_text.config(state=tk.DISABLED)
    
    def _update_filter_class_state(self):
        """Update the filter class combobox state based on enable checkbox."""
        if hasattr(self, 'control_filter_class_combo'):
            if self.control_enable_filter_class_var.get():
                self.control_filter_class_combo.config(state='readonly')
            else:
                self.control_filter_class_combo.config(state='disabled')
    
    def on_control_select(self, event=None):
        """Handle script selection in control panel listbox."""
        selection = self.control_listbox.curselection()
        if not selection:
            return
        
        idx = selection[0]
        # Store the selected index to preserve it if listbox loses focus
        self.control_last_selected_index = idx
        
        category = self.control_category_var.get()
        if category not in self.control_panel_scripts:
            return
        script = self.control_panel_scripts[category][idx]
        
        # Keep Display Mode box visible (Filter Class is now inside it)
        # Only update filter class if the model has changed, to preserve user's selection
        # We'll update it when the segmentation model changes, not when script is selected
        if script['file'] == 'detect_segmentation_colors.py':
            # Only update if we don't have classes yet or if the model path has changed
            # This preserves the user's filter class selection
            current_values = self.control_filter_class_combo['values'] if hasattr(self, 'control_filter_class_combo') else []
            if not current_values:
                # No classes loaded yet, load them based on current segmentation model
                seg_model = self.control_seg_model_var.get().strip()
                if seg_model:
                    # Try to get the full path if it's a relative path
                    seg_model_path = Path(seg_model)
                    if not seg_model_path.is_absolute():
                        # Check if it exists in project root first
                        potential_path = PROJECT_ROOT / seg_model
                        if potential_path.exists():
                            seg_model_path = potential_path
                        else:
                            # If not found locally, use the model name directly
                            # Ultralytics will download it if needed
                            seg_model_path = seg_model
                    else:
                        seg_model_path = seg_model_path
                    
                    # Try to get classes - get_model_classes will handle model loading/downloading
                    classes = self.get_model_classes(str(seg_model_path))
                    if classes:
                        self._update_filter_class_dropdown(classes, str(seg_model_path))
                    else:
                        self._update_filter_class_dropdown(None)
                else:
                    self._update_filter_class_dropdown(None)
            # If classes are already loaded, don't reset them - preserve user's selection
        else:
            # For other scripts, update filter class state
            self._update_filter_class_state()
        
        # Update description with better formatting
        self.control_desc_text.config(state=tk.NORMAL)
        self.control_desc_text.delete(1.0, tk.END)
        
        # Configure text tags for better formatting
        self.control_desc_text.tag_config("title", font=('Arial', 14, 'bold'), foreground='#2c3e50')
        self.control_desc_text.tag_config("label", font=('Arial', 11, 'bold'), foreground='#34495e')
        self.control_desc_text.tag_config("value", font=('Arial', 12), foreground='#2c3e50')
        self.control_desc_text.tag_config("description", font=('Arial', 12), foreground='#34495e')
        
        # Insert formatted text
        self.control_desc_text.insert(tk.END, script['name'], "title")
        self.control_desc_text.insert(tk.END, "\n\n")
        self.control_desc_text.insert(tk.END, "File: ", "label")
        self.control_desc_text.insert(tk.END, f"{script['file']}\n\n", "value")
        self.control_desc_text.insert(tk.END, "Description: ", "label")
        self.control_desc_text.insert(tk.END, f"{script['description']}\n\n", "description")
        self.control_desc_text.insert(tk.END, "Category: ", "label")
        self.control_desc_text.insert(tk.END, f"{category}", "value")
        
        if script.get("requires_model"):
            assigned_model = self.get_model_assignment_for_file(script['file'])
            if not assigned_model:
                assigned_model = script.get("default_model", "Not set")
            self.control_desc_text.insert(tk.END, "\n\n")
            self.control_desc_text.insert(tk.END, "Model: ", "label")
            self.control_desc_text.insert(tk.END, f"{assigned_model}", "value")
        
        self.control_desc_text.config(state=tk.DISABLED)
        
        self.status_label.config(text=f"Control Panel: {script['name']}")
        
        # Update SAM model visibility
        self.update_control_sam_model()
        
        # Update model dropdown based on selected script
        self.update_control_model_dropdown(script)
        
        # Update filter class dropdown if this script uses it and a model is selected
        if script['file'] == 'detect_segmentation_colors.py':
            # For detect_segmentation_colors.py, use segmentation model
            seg_model = self.control_seg_model_var.get().strip()
            if seg_model:
                # Try to get the full path if it's a relative path
                seg_model_path = Path(seg_model)
                if not seg_model_path.is_absolute():
                    seg_model_path = PROJECT_ROOT / seg_model
                else:
                    seg_model_path = seg_model_path
                
                if seg_model_path.exists():
                    classes = self.get_model_classes(str(seg_model_path))
                    # Only show classes from the selected model, no fallback
                    self._update_filter_class_dropdown(classes, str(seg_model_path))
                else:
                    # Model path doesn't exist, clear dropdown
                    self._update_filter_class_dropdown(None)
            else:
                # No segmentation model selected, clear dropdown
                self._update_filter_class_dropdown(None)
        elif script['file'] == 'detect_object.py':
            # For detect_object.py, filter class is not used in Display Mode
            # Filter class functionality is handled elsewhere if needed
            pass
    
    def update_control_sam_model(self):
        """Update SAM model selection visibility based on selected script."""
        if not hasattr(self, 'control_listbox'):
            return
        selection = self.control_listbox.curselection()
        if not selection:
            self.control_sam_model_frame.pack_forget()
            return
        
        idx = selection[0]
        category = self.control_category_var.get()
        if category not in self.control_panel_scripts:
            return
        script = self.control_panel_scripts[category][idx]
        
        # Show/hide SAM model selection
        if script.get("model_type") == "sam" or script.get("sam_model_type"):
            self.control_sam_model_frame.pack(fill=tk.X, padx=10, pady=5)
            sam_type = script.get("sam_model_type", "vit_b")
            self.control_sam_model_var.set(sam_type)
        else:
            self.control_sam_model_frame.pack_forget()
    
    def get_model_classes(self, model_path):
        """Extract class names from a model file or its associated YAML file.
        
        Returns:
            list: List of class names, or None if unable to extract
        """
        try:
            import yaml
        except ImportError:
            # PyYAML not installed, skip YAML parsing
            yaml = None
        
        # Convert to Path if it's a string
        if isinstance(model_path, str):
            model_path = Path(model_path)
        else:
            model_path = Path(model_path)
        
        # Method 1: Try to load the model directly and get classes
        try:
            from ultralytics import YOLO
            model = YOLO(str(model_path))
            if hasattr(model, 'names') and model.names:
                # Convert dict to sorted list of class names
                classes = [model.names[i] for i in sorted(model.names.keys())]
                return classes
        except Exception as e:
            # Model loading failed, try YAML method
            pass
        
        # Method 2: Try to find and parse associated YAML file
        # Check common locations for YAML files
        yaml_candidates = []
        
        # Also check if model path contains hints about dataset
        if "modanet" in str(model_path).lower():
            yaml_candidates.append(PROJECT_ROOT / "modanet_segmentation.yaml")
            yaml_candidates.append(PROJECT_ROOT / "modanet.yaml")
        elif "deepfashion" in str(model_path).lower():
            yaml_candidates.append(PROJECT_ROOT / "deepfashion2.yaml")
        
        # Add other common locations
        yaml_candidates.extend([
            # Same directory as model
            model_path.parent / f"{model_path.stem}.yaml",
            # Project root with model name
            PROJECT_ROOT / f"{model_path.stem}.yaml",
            # Common dataset YAML names
            PROJECT_ROOT / "modanet_segmentation.yaml",
            PROJECT_ROOT / "modanet.yaml",
            PROJECT_ROOT / "deepfashion2.yaml",
            # Check in runs directory structure (e.g., runs/segment/modanet_segmentation3 -> modanet_segmentation.yaml)
            model_path.parent.parent / f"{model_path.parent.name}.yaml",
            # Check parent directory name (e.g., modanet_segmentation3 -> modanet_segmentation.yaml)
            PROJECT_ROOT / f"{model_path.parent.name.replace('3', '').replace('2', '').replace('1', '')}.yaml",
        ])
        
        if yaml is not None:
            for yaml_path in yaml_candidates:
                if yaml_path.exists():
                    try:
                        with open(yaml_path, 'r') as f:
                            yaml_data = yaml.safe_load(f)
                        
                        if 'names' in yaml_data:
                            names = yaml_data['names']
                            if isinstance(names, dict):
                                # Convert dict to sorted list
                                classes = [names[i] for i in sorted(names.keys())]
                                return classes
                            elif isinstance(names, list):
                                return names
                    except Exception as e:
                        continue
        
        return None
    
    def on_control_video_quality_change(self, event=None):
        """Handle video quality selection change and update width, height, and fps variables."""
        quality_str = self.control_video_quality_var.get()
        
        # Parse the quality string: "width x height @ fps FPS (description)"
        # Example: "640x480 @ 15 FPS (Fast)"
        import re
        match = re.match(r'(\d+)x(\d+)\s*@\s*(\d+)\s*FPS', quality_str)
        if match:
            width = match.group(1)
            height = match.group(2)
            fps = match.group(3)
            self.control_video_width_var.set(width)
            self.control_video_height_var.set(height)
            self.control_video_fps_var.set(fps)
    
    def _update_filter_class_dropdown(self, classes, model_path=None):
        """Update the filter class dropdown with classes from the model.
        
        Args:
            classes: List of class names, or None to clear the dropdown
            model_path: Path to the model (for logging)
        """
        if not hasattr(self, 'control_filter_class_combo'):
            return
        
        if classes is None or len(classes) == 0:
            # Clear the dropdown - no classes available
            self.control_filter_class_combo['values'] = []
            self.control_filter_class_var.set("")
            if hasattr(self, 'status_label'):
                self.status_label.config(text="Filter class: No classes available")
        else:
            # Use model classes
            # Sort alphabetically and add "None (all classes)" option
            sorted_classes = sorted(classes) + ["None (all classes)"]
            
            # Preserve current selection if it's still valid in the new list
            current_selection = self.control_filter_class_var.get()
            
            # Update the dropdown values
            self.control_filter_class_combo['values'] = sorted_classes
            
            # Only reset selection if current selection is not in the new list
            if current_selection and current_selection in sorted_classes:
                # Keep the current selection
                self.control_filter_class_var.set(current_selection)
            else:
                # Reset to first class if current selection is invalid
                if sorted_classes:
                    self.control_filter_class_var.set(sorted_classes[0])
            
            model_name = Path(model_path).name if model_path else "model"
            status_text = f"Filter class: {len(classes)} classes from {model_name}"
            if hasattr(self, 'status_label'):
                self.status_label.config(text=status_text)
    
    def is_barcode_model(self, model_path, model_info):
        """Check if a model is relevant for barcode/QR/datamatrix detection."""
        model_name_lower = model_info.get('name', '').lower()
        model_path_str = str(model_path).lower()
        
        # Keywords that indicate barcode/QR/datamatrix models
        barcode_keywords = [
            'barcode', 'qr', 'qrcode', 'datamatrix', 'data-matrix',
            'code128', 'code39', 'ean13', 'ean8', 'upca', 'upce',
            'itf', 'qrdet', 'barcode-detection'
        ]
        
        # Keywords that indicate models NOT for barcode detection
        exclude_keywords = [
            'seg', 'segmentation', 'modanet', 'deepfashion', 'fashion',
            'garment', 'clothing', 'coco'  # COCO models are general object detection, not barcode-specific
        ]
        
        # Check if model name or path contains barcode keywords
        has_barcode_keyword = any(keyword in model_name_lower or keyword in model_path_str 
                                 for keyword in barcode_keywords)
        
        # Check if model name or path contains exclusion keywords
        has_exclude_keyword = any(keyword in model_name_lower or keyword in model_path_str 
                                 for keyword in exclude_keywords)
        
        # If it has barcode keywords and doesn't have exclusion keywords, it's a barcode model
        if has_barcode_keyword and not has_exclude_keyword:
            return True
        
        # Also check model classes if available (optional, more thorough check)
        try:
            classes = self.get_model_classes(model_info.get('path', model_path))
            if classes:
                classes_lower = [c.lower() for c in classes]
                # Check if any class name contains barcode-related keywords
                has_barcode_class = any(
                    any(keyword in cls for keyword in barcode_keywords)
                    for cls in classes_lower
                )
                # Exclude if classes are clearly not barcode-related (e.g., fashion items)
                has_exclude_class = any(
                    any(keyword in cls for keyword in ['bag', 'belt', 'boots', 'footwear', 
                                                       'outer', 'dress', 'sunglasses', 'scarf',
                                                       'pants', 'top', 'shorts', 'skirt', 'headwear',
                                                       'person', 'car', 'dog', 'cat'])  # Common COCO classes
                    for cls in classes_lower
                )
                if has_barcode_class and not has_exclude_class:
                    return True
        except:
            # If we can't check classes, rely on name/path keywords only
            pass
        
        return False
    
    def update_control_model_dropdown(self, script):
        """Update the model dropdown in Display Mode based on selected script."""
        if not hasattr(self, 'control_seg_model_combo'):
            return
        
        if script['file'] == 'detect_qr_datamatrix.py':
            # For QR & DataMatrix Detection, show only barcode/QR/datamatrix relevant models
            # QReader has its own built-in model, so custom model is optional
            all_models = self.model_manager.get_models_by_type()
            model_values = []
            
            # Filter models to only include barcode/QR/datamatrix relevant ones
            for model_path, model_info in all_models.items():
                if self.is_barcode_model(model_path, model_info):
                    # Use relative path if available, otherwise use the path
                    if model_info.get('relative_path'):
                        model_values.append(model_info['relative_path'])
                    else:
                        # Try to make it relative to project root
                        try:
                            rel_path = Path(model_path).relative_to(PROJECT_ROOT)
                            model_values.append(str(rel_path))
                        except:
                            model_values.append(model_path)
            
            # Add common barcode model names only if they actually exist
            common_barcode_models = [
                "yolov8s-barcode.pt",
                "barcode_detection.pt",
                "qr_barcode_detector.pt",
                "qrdet.pt"
            ]
            for model_name in common_barcode_models:
                # Only add if file exists or if it's not already in the list
                potential_path = PROJECT_ROOT / model_name
                if potential_path.exists() and model_name not in model_values:
                    model_values.append(model_name)
            
            # Remove duplicates and sort
            model_values = sorted(list(set(model_values)))
            
            # Update combobox values
            self.control_seg_model_combo['values'] = model_values
            
            # Clear model selection for QR & DataMatrix Detection (QReader doesn't need it)
            # User can manually select a custom model if they have one
            current_value = self.control_seg_model_var.get()
            # Only keep current value if it exists in the list and the file actually exists
            if current_value in model_values:
                # Check if file exists
                potential_path = PROJECT_ROOT / current_value
                if not potential_path.exists() and not Path(current_value).is_absolute():
                    # File doesn't exist, clear the selection
                    self.control_seg_model_var.set("")
            else:
                # Clear selection - QReader works without custom model
                self.control_seg_model_var.set("")
        elif script['file'] == 'detect_segmentation_colors.py':
            # For Segmentation with Colors, show segmentation models
            seg_models = [
                "Seg_Models/yolo11x-seg.pt", 
                "Seg_Models/yolov8x-seg.pt", 
                "Seg_Models/yolo11m-seg.pt", 
                "Seg_Models/yolo11l-seg.pt", 
                "Seg_Models/yolov8m-seg.pt", 
                "Seg_Models/yolov8l-seg.pt",
                "Seg_Models/modanet_segmentation3/weights/best.pt"
            ]
            self.control_seg_model_combo['values'] = seg_models
            # Keep current value if it's valid, otherwise set default
            current_value = self.control_seg_model_var.get()
            if current_value not in seg_models:
                self.control_seg_model_var.set("Seg_Models/yolo11x-seg.pt")
        else:
            # For other scripts, show all models
            all_models = self.model_manager.get_models_by_type()
            model_values = []
            
            for model_path, model_info in all_models.items():
                if model_info.get('relative_path'):
                    model_values.append(model_info['relative_path'])
                else:
                    try:
                        rel_path = Path(model_path).relative_to(PROJECT_ROOT)
                        model_values.append(str(rel_path))
                    except:
                        model_values.append(model_path)
            
            model_values = sorted(list(set(model_values)))
            self.control_seg_model_combo['values'] = model_values
            
            # Set default if current value is not in list
            current_value = self.control_seg_model_var.get()
            if current_value not in model_values and model_values:
                self.control_seg_model_var.set(model_values[0])
            elif not model_values:
                self.control_seg_model_var.set("")
    
    def on_control_seg_model_change(self, event=None):
        """Handle segmentation model selection change in control panel.
        Automatically updates the filter class dropdown with classes from the selected model."""
        seg_model = self.control_seg_model_var.get().strip()
        if seg_model:
            # Try to get the full path if it's a relative path
            seg_model_path = Path(seg_model)
            if not seg_model_path.is_absolute():
                # Check if it exists in project root first
                potential_path = PROJECT_ROOT / seg_model
                if potential_path.exists():
                    seg_model_path = potential_path
                else:
                    # If not found locally, use the model name directly
                    # Ultralytics will download it if needed
                    seg_model_path = seg_model
            else:
                seg_model_path = seg_model_path
            
            # Try to get classes - get_model_classes will handle model loading/downloading
            # Even if the file doesn't exist locally, ultralytics can download it
            classes = self.get_model_classes(str(seg_model_path))
            if classes:
                self._update_filter_class_dropdown(classes, str(seg_model_path))
            else:
                # If we couldn't extract classes, clear the dropdown
                self._update_filter_class_dropdown(None)
        else:
            # No segmentation model selected, clear the dropdown
            self._update_filter_class_dropdown(None)
    
    def get_selected_control_script(self):
        """Get the currently selected script info from control panel."""
        if not hasattr(self, 'control_listbox'):
            return None
        
        selection = self.control_listbox.curselection()
        idx = None
        
        if selection:
            idx = selection[0]
            # Update stored index
            self.control_last_selected_index = idx
        elif hasattr(self, 'control_last_selected_index') and self.control_last_selected_index is not None:
            # Use stored index if current selection is empty (listbox lost focus)
            idx = self.control_last_selected_index
            # Restore the selection visually
            self.control_listbox.selection_set(idx)
            self.control_listbox.see(idx)
        
        if idx is None:
            messagebox.showwarning("No Selection", "Please select a script to run.")
            return None
        
        category = self.control_category_var.get()
        if category not in self.control_panel_scripts:
            return None
        
        if idx >= len(self.control_panel_scripts[category]):
            messagebox.showwarning("No Selection", "Please select a script to run.")
            return None
        
        script = self.control_panel_scripts[category][idx]
        return script
    
    def run_selected_control_script(self, event=None):
        """Run the selected script from control panel."""
        script = self.get_selected_control_script()
        if not script:
            return
        
        # Get the index of the selected script
        selection = self.control_listbox.curselection()
        idx = selection[0] if selection else None

        cmd = _command_for_script(script)
        if cmd is None:
            messagebox.showerror(
                "File Not Found",
                f"Script not found: {script['file']}\n(Install the package: pip install -e .)"
            )
            return

        # Get assigned model if required
        env_vars = {}
        if script.get("requires_model"):
            assigned_model = self.get_model_assignment_for_file(script['file'])
            if not assigned_model:
                assigned_model = script.get("default_model")
            
            # Handle SAM model type
            if script.get("model_type") == "sam" or script.get("sam_model_type"):
                sam_model_type = self.control_sam_model_var.get()
                env_vars["SAM_MODEL_TYPE"] = sam_model_type
                self.control_log_output(f"Using SAM model: {sam_model_type}\n")
                if script.get("model_type") != "sam":
                    if assigned_model:
                        env_vars["YOLO_MODEL_PATH"] = assigned_model
                        self.control_log_output(f"Using YOLO model: {assigned_model}\n")
            elif assigned_model:
                env_vars["YOLO_MODEL_PATH"] = assigned_model
                self.control_log_output(f"Using model: {assigned_model}\n")
        
        # Check if recording is enabled
        if script.get("requires_model") and self.control_record_var.get():
            recordings_dir = PROJECT_ROOT / "recordings"
            recordings_dir.mkdir(exist_ok=True)
            
            from datetime import datetime
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            script_name = script['file'].replace('.py', '').replace('/', '_')
            video_filename = f"{script_name}_{timestamp}.mp4"
            video_path = recordings_dir / video_filename
            
            env_vars["RECORD_VIDEO"] = "1"
            env_vars["RECORD_VIDEO_PATH"] = str(video_path)
            self.control_log_output(f"Recording enabled: {video_path}\n")
            self.control_record_status_label.config(text=f"Recording to: {video_filename}", fg='#e74c3c')
        else:
            self.control_record_status_label.config(text="", fg='#7f8c8d')
        
        # Add optional YOLO model for QR & DataMatrix Detection script
        if script['file'] == 'detect_qr_datamatrix.py':
            # Allow optional YOLO model for barcode detection
            assigned_model = self.get_model_assignment_for_file(script['file'])
            if assigned_model:
                env_vars["YOLO_MODEL_PATH"] = assigned_model
                self.control_log_output(f"Using YOLO model for barcode detection: {assigned_model}\n")
            else:
                self.control_log_output(f"No YOLO model assigned - will use OpenCV/pyzbar fallback\n")
        
        # Add camera index (for all scripts that use camera)
        try:
            camera_index = int(self.control_camera_index_var.get().strip())
            if camera_index < 0:
                camera_index = 0
                self.control_camera_index_var.set("0")
            env_vars["CAMERA_INDEX"] = str(camera_index)
            self.control_log_output(f"Camera index: {camera_index}\n")
        except:
            # Default to 0 if invalid input
            env_vars["CAMERA_INDEX"] = "0"
            self.control_camera_index_var.set("0")
            self.control_log_output(f"Camera index: 0 (default)\n")
        
        # Add filter class name (for Object Identification and Segmentation with Colors scripts)
        # Only apply filter if enabled
        if script['file'] in ['detect_object.py', 'detect_segmentation_colors.py']:
            if self.control_enable_filter_class_var.get():
                filter_class = self.control_filter_class_var.get().strip()
                if filter_class and filter_class != "None (all classes)":
                    env_vars["FILTER_CLASS_NAME"] = filter_class
                    self.control_log_output(f"Filter class: {filter_class} (enabled)\n")
                else:
                    env_vars["FILTER_CLASS_NAME"] = ""
                    self.control_log_output(f"Filter class: None (showing all classes, but filter is enabled)\n")
            else:
                # Filter is disabled, don't set FILTER_CLASS_NAME (scripts will show all classes)
                self.control_log_output(f"Filter class: Disabled (showing all classes)\n")
        
        # Add display mode, model selection, and confidence toggle for Segmentation with Colors
        if script['file'] == 'detect_segmentation_colors.py':
            display_mode = self.control_seg_display_var.get().strip().lower()
            if display_mode in ['box', 'mask']:
                env_vars["SEG_DISPLAY_MODE"] = display_mode
                self.control_log_output(f"Display mode: {display_mode}\n")
            else:
                env_vars["SEG_DISPLAY_MODE"] = "box"
                self.control_log_output(f"Display mode: box (default)\n")
            
            # Segmentation model selection
            seg_model = self.control_seg_model_var.get().strip()
            if seg_model:
                env_vars["SEG_MODEL_PATH"] = seg_model
                self.control_log_output(f"Segmentation model: {seg_model}\n")
            
            # Confidence score toggle
            show_confidence = self.control_show_confidence_var.get()
            env_vars["SHOW_CONFIDENCE"] = "1" if show_confidence else "0"
            self.control_log_output(f"Show confidence: {'Yes' if show_confidence else 'No'}\n")
            
            show_color = self.control_show_color_var.get()
            env_vars["SHOW_COLOR"] = "1" if show_color else "0"
            self.control_log_output(f"Show detected color: {'Yes' if show_color else 'No'}\n")
            
            red_mask = self.control_red_mask_var.get()
            env_vars["RED_MASK"] = "1" if red_mask else "0"
            self.control_log_output(f"Red mask: {'Yes' if red_mask else 'No'}\n")
        
        # Add optional YOLO model for QR & DataMatrix Detection script
        if script['file'] == 'detect_qr_datamatrix.py':
            # Use model from Display Mode dropdown
            selected_model = self.control_seg_model_var.get().strip()
            if selected_model:
                # Try to get the full path if it's a relative path
                model_path = Path(selected_model)
                if not model_path.is_absolute():
                    potential_path = PROJECT_ROOT / selected_model
                    if potential_path.exists():
                        env_vars["YOLO_MODEL_PATH"] = str(potential_path)
                        self.control_log_output(f"Using custom YOLO model for barcode/DataMatrix detection: {selected_model}\n")
                    else:
                        # File doesn't exist, don't set it
                        self.control_log_output(f"Note: Custom model '{selected_model}' not found. QReader will use its built-in model for QR codes.\n")
                else:
                    if Path(selected_model).exists():
                        env_vars["YOLO_MODEL_PATH"] = selected_model
                        self.control_log_output(f"Using custom YOLO model for barcode/DataMatrix detection: {selected_model}\n")
                    else:
                        self.control_log_output(f"Note: Custom model '{selected_model}' not found. QReader will use its built-in model for QR codes.\n")
            else:
                # Also check if model is assigned via Models tab
                assigned_model = self.get_model_assignment_for_file(script['file'])
                if assigned_model:
                    if Path(assigned_model).exists():
                        env_vars["YOLO_MODEL_PATH"] = assigned_model
                        self.control_log_output(f"Using custom YOLO model for barcode/DataMatrix detection: {assigned_model}\n")
                    else:
                        self.control_log_output(f"Note: Assigned model '{assigned_model}' not found. QReader will use its built-in model for QR codes.\n")
                else:
                    self.control_log_output(f"No custom model selected - QReader will use its built-in YOLOv8 model for QR detection\n")
        
        # Add video quality settings - apply to ALL scripts
        try:
            video_width = self.control_video_width_var.get().strip()
            video_height = self.control_video_height_var.get().strip()
            video_fps = self.control_video_fps_var.get().strip()
            
            try:
                width_val = int(video_width)
                if width_val < 320 or width_val > 1920:
                    width_val = 640
                    self.control_video_width_var.set("640")
            except:
                width_val = 640
                self.control_video_width_var.set("640")
            
            try:
                height_val = int(video_height)
                if height_val < 240 or height_val > 1080:
                    height_val = 480
                    self.control_video_height_var.set("480")
            except:
                height_val = 480
                self.control_video_height_var.set("480")
            
            try:
                fps_val = int(video_fps)
                if fps_val < 5 or fps_val > 60:
                    fps_val = 15
                    self.control_video_fps_var.set("15")
            except:
                fps_val = 15
                self.control_video_fps_var.set("15")
            
            env_vars["VIDEO_WIDTH"] = str(width_val)
            env_vars["VIDEO_HEIGHT"] = str(height_val)
            env_vars["VIDEO_FPS"] = str(fps_val)
            self.control_log_output(f"Video quality: {width_val}x{height_val} @ {fps_val} FPS\n")
        except Exception as e:
            env_vars["VIDEO_WIDTH"] = "640"
            env_vars["VIDEO_HEIGHT"] = "480"
            env_vars["VIDEO_FPS"] = "15"
            self.control_log_output(f"Using default video quality: 640x480 @ 15 FPS\n")
        
        # Add frame optimization settings (for QR/DataMatrix detection and other scripts)
        frame_stabilization = self.control_frame_stabilization_var.get()
        frame_enhancement = self.control_frame_enhancement_var.get()
        
        env_vars["FRAME_STABILIZATION"] = "1" if frame_stabilization else "0"
        env_vars["FRAME_ENHANCEMENT"] = "1" if frame_enhancement else "0"
        
        try:
            upscale_factor = float(self.control_frame_upscale_var.get())
            # Validate upscale factor (between 1.0 and 3.0)
            if upscale_factor < 1.0:
                upscale_factor = 1.0
            elif upscale_factor > 3.0:
                upscale_factor = 3.0
            env_vars["FRAME_UPSCALE"] = str(upscale_factor)
            self.control_log_output(f"Frame optimization: Stabilization={'ON' if frame_stabilization else 'OFF'}, Enhancement={'ON' if frame_enhancement else 'OFF'}, Upscale={upscale_factor}x\n")
        except:
            env_vars["FRAME_UPSCALE"] = "1.0"
            self.control_log_output(f"Frame optimization: Using default upscale factor (1.0)\n")
        
        # Check if already running
        if script['file'] in self.running_processes:
            response = messagebox.askyesno(
                "Script Already Running",
                f"{script['name']} is already running.\n\n"
                "Do you want to stop it and start a new instance?"
            )
            if response:
                self.stop_script(script['file'])
            else:
                return
        
        # Log to output
        self.control_log_output(f"Starting: {script['name']}\n")
        self.control_log_output(f"File: {script['file']}\n")
        if env_vars:
            self.control_log_output(f"Model: {env_vars.get('YOLO_MODEL_PATH', 'N/A')}\n")
        self.control_log_output("-" * 50 + "\n")
        
        try:
            if script['file'].endswith('.py') or not script['file'].endswith('.sh'):
                process = subprocess.Popen(
                    cmd,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    text=True,
                    bufsize=1,
                    universal_newlines=True,
                    env={**os.environ, **env_vars}
                )
            else:
                sh_path = PROJECT_ROOT / script['file']
                process = subprocess.Popen(
                    ['bash', str(sh_path)],
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    text=True,
                    bufsize=1,
                    universal_newlines=True,
                    env={**os.environ, **env_vars}
                )
            
            self.running_processes[script['file']] = process
            self.running_script_file = script['file']
            self.running_script_index = idx
            self.status_label.config(text=f"🟢 Running: {script['name']}")
            
            # Start thread to read output
            import threading
            thread = threading.Thread(
                target=self.read_control_process_output,
                args=(process, script['file']),
                daemon=True
            )
            thread.start()
            
        except Exception as e:
            self.control_log_output(f"Error: {str(e)}\n")
            messagebox.showerror("Error", f"Failed to start script:\n{str(e)}")
    
    def read_control_process_output(self, process, script_file):
        """Read output from running process in control panel."""
        try:
            for line in iter(process.stdout.readline, ''):
                if line:
                    self.control_log_output(line)
            
            process.wait()
            
            if process.returncode == 0:
                self.control_log_output(f"\n✓ Process completed successfully.\n")
            else:
                self.control_log_output(f"\n✗ Process exited with code {process.returncode}.\n")
            
            # Remove from running processes
            if script_file in self.running_processes:
                del self.running_processes[script_file]
            
            # Clear running script state
            if script_file == self.running_script_file:
                self.running_script_file = None
                self.running_script_index = None
            
            self.status_label.config(text="Ready")
            self.root.after(0, lambda: self.control_record_status_label.config(text="", fg='#7f8c8d'))
            
        except Exception as e:
            self.control_log_output(f"Error reading output: {str(e)}\n")
    
    def stop_running_control_script(self):
        """Stop the currently selected running script from control panel."""
        script = self.get_selected_control_script()
        if not script:
            return
        
        if script['file'] not in self.running_processes:
            messagebox.showinfo("Not Running", f"{script['name']} is not currently running.")
            return
        
        self.stop_script(script['file'])
    
    def control_log_output(self, text):
        """Add text to control panel output window (thread-safe)."""
        self.root.after(0, self._append_control_output, text)
    
    def _append_control_output(self, text):
        """Append text to control panel output (called from main thread)."""
        if hasattr(self, 'control_output_text'):
            self.control_output_text.insert(tk.END, text)
            self.control_output_text.see(tk.END)


def main():
    """Main entry point."""
    root = tk.Tk()
    app = ScriptLauncher(root)
    
    # Handle window close
    def on_closing():
        # Stop all running processes
        for script_file, process in list(app.running_processes.items()):
            try:
                process.terminate()
                process.wait(timeout=1)
            except:
                process.kill()
        root.destroy()
    
    root.protocol("WM_DELETE_WINDOW", on_closing)
    root.mainloop()


if __name__ == "__main__":
    main()

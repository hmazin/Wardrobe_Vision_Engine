# Image Detection V1 - Fashion & Garment Detection System

A comprehensive computer vision project focused on fashion and garment detection using YOLO (You Only Look Once) models. This project includes data preprocessing, model training, and real-time inference applications with color identification capabilities.

## Project Overview

This project implements a complete pipeline for:
- **Fashion/Garment Detection**: Detecting and classifying clothing items in images and live video
- **Color Identification**: Analyzing detected objects to identify their colors using Lab color space
- **Real-time Inference**: Camera-based live detection and classification
- **Custom Model Training**: Training YOLO models on fashion datasets (DeepFashion2, ModaNet)

## Quick Start - GUI Launcher

The easiest way to access all scripts is through the GUI launcher:

```bash
python gui_launcher.py
```

The GUI launcher provides:
- **Categorized Script List**: All scripts organized by category (Real-time Detection, Training, Data Conversion, Utilities)
- **Script Descriptions**: Detailed information about each script
- **One-Click Execution**: Run any script with a double-click or button press
- **Real-time Output**: View script output in the integrated console
- **Process Management**: Stop running scripts easily
- **Model Management**: Select and assign models to detection scripts
- **Model Discovery**: Automatically scans for all `.pt` model files in the project
- **Video Recording**: Record detection sessions with timestamped filenames

**Categories:**
- **Real-time Detection**: Camera-based detection applications
- **Model Training**: Scripts for training custom YOLO models
- **Data Conversion**: Tools for converting datasets to YOLO format
- **Utilities**: Helper scripts and utilities

### Model Management

The GUI launcher includes a comprehensive model management system:

1. **Model Discovery**: Automatically scans for all `.pt` model files in:
   - Project root directory
   - `runs/detect/` subdirectories
   - External paths (e.g., `/home/tensi/runs/detect`)

2. **Model Information**: For each model, displays:
   - Model name and type (pretrained, trained, segmentation)
   - File size in MB
   - Last modification date
   - Full file path

3. **Model Assignment**: 
   - Assign specific models to each detection script
   - Models are filtered by type (e.g., segmentation models for segmentation scripts)
   - Assignments are saved in `gui_config.json`
   - Double-click on a script in the "Model Assignments" tab to change its model

4. **Model Selection**: 
   - When selecting a detection script, choose from available models in the dropdown
   - The selected model is automatically assigned and saved
   - Models are passed to scripts via `YOLO_MODEL_PATH` environment variable

**Using Models:**
- All detection scripts now check for the `YOLO_MODEL_PATH` environment variable
- If set (by the GUI launcher), the script uses that model
- Otherwise, scripts fall back to their default models
- This allows easy model switching without editing code

### Video Recording

The GUI launcher includes a video recording feature for all detection scripts:

1. **Enable Recording**: Check the "🔴 Record Video" checkbox before running a detection script
2. **Automatic Naming**: Recordings are saved with timestamps in the format: `{script_name}_{timestamp}.mp4`
3. **Storage Location**: All recordings are saved in the `recordings/` directory (created automatically)
4. **Visual Indicator**: When recording, the detection window title shows "[RECORDING]"
5. **Format**: Videos are saved as MP4 files optimized for Microsoft Teams compatibility (H.264 codec preferred)

**Usage:**
- Select a detection script
- Check the "Record Video" checkbox
- Run the script
- The video will be saved automatically when you quit (press 'q')
- Recording status is shown in the GUI

**Note**: Recording is only available for real-time detection scripts (not training or data conversion scripts).

### Converting Existing Videos

If you have existing video files that need to be converted to Teams-compatible format, use the conversion utility:

**Convert a single video:**
```bash
python convert_videos_to_teams.py path/to/video.avi
```

**Convert all videos in recordings directory:**
```bash
python convert_videos_to_teams.py
```

**Convert with custom output:**
```bash
python convert_videos_to_teams.py input.avi -o output.mp4
```

**Overwrite existing files:**
```bash
python convert_videos_to_teams.py --overwrite
```

The converter uses ffmpeg to create Teams-compatible MP4 files with H.264 codec. Make sure ffmpeg is installed:
- Ubuntu/Debian: `sudo apt-get install ffmpeg`
- macOS: `brew install ffmpeg`
- Windows: Download from https://ffmpeg.org/download.html

**Video Codec Compatibility:**
- The system automatically tries multiple codecs optimized for Microsoft Teams:
  1. **H264** - H.264 codec (best for Teams, native support)
  2. **avc1** - Alternative H.264 implementation
  3. **X264** - x264 encoder variant
  4. **mp4v** - MPEG-4 Part 2 (fallback, Teams compatible)
  5. **MJPG** - Motion JPEG (last resort)
- Videos are saved as `.mp4` files for Teams compatibility
- The system automatically selects the best available codec on your system
- All codecs used are compatible with Microsoft Teams for direct sharing

## Project Structure

### Data Conversion Scripts

#### `convert_deepfashion2_to_yolo.py`
Converts DeepFashion2 dataset from Kaggle format to YOLO format. Maps 13 DeepFashion2 categories to 6 consolidated garment classes:
- **Class 0 (top)**: short sleeve top, long sleeve top, vest, sling
- **Class 1 (outerwear)**: short sleeve outwear, long sleeve outwear
- **Class 2 (shorts)**: shorts
- **Class 3 (trousers)**: trousers
- **Class 4 (skirt)**: skirt
- **Class 5 (dress)**: short sleeve dress, long sleeve dress, vest dress, sling dress

**Configuration:**
- Input: `/home/tensi/datasets/DeepFashion2_kaggle/DeepFashion2`
- Output: `/home/tensi/datasets/deepfashion2_yolo`
- Supports train/validation splits
- Optional image subsampling for quick tests

#### `convert_modanet.py`
Converts ModaNet COCO format annotations to YOLO format using Ultralytics converter.

#### `clean_modanet_coco.py`
Cleans ModaNet COCO annotations by removing invalid bounding boxes (missing, zero-size, or None values).

#### `link_modanet_images.py`
Creates symbolic links from original ModaNet images to YOLO dataset structure.

### Training Scripts

#### `train_deepfashion2.py`
Trains YOLOv8 models on DeepFashion2 dataset:
- Base model: YOLOv8n (nano) or YOLOv8s (small)
- Image size: 512x512
- Epochs: 15
- Batch size: 16
- Mixed precision training (AMP)
- GPU support

**Output:** Trained weights saved to `runs/detect/deepfashion2_garments_dev_py/weights/`

#### `train_deepfashion2_V2`
Alternative training script (empty file, likely placeholder).

### Inference Applications

#### `TENSI_Yolo8.py`
Basic YOLO object detection using camera feed:
- Uses YOLOv8x (extra large) pre-trained model
- Real-time detection with bounding boxes
- Supports all COCO classes (80 classes)
- Press 'q' to quit

#### `TENSI_Object_Identification`
Object detection with class filtering:
- Configurable target class (e.g., "person" only)
- Uses YOLOv8m (medium) model
- Adjustable confidence threshold
- Can filter to show only specific object classes

#### `TENSI_Garment_Identification`
Custom garment detection with color identification:
- Uses trained DeepFashion2 model (`best.pt`)
- Detects 6 garment classes (top, outerwear, shorts, trousers, skirt, dress)
- **Color Analysis**: Extracts color from detected garments using Lab color space
- Displays: `{class_name} ({color_name}) {confidence}`
- Color-coded bounding boxes matching detected garment colors

#### `TENSI_Yolo8_Colors`
General object detection with color identification:
- Uses YOLOv8x pre-trained model (all COCO classes)
- Color analysis for any detected object
- Same color identification system as garment detector

#### `TENSI_Yolo8Seg_Colors`
Segmentation-based detection with color identification:
- Uses YOLOv8x-seg (segmentation model)
- More accurate color extraction using segmentation masks
- Better color analysis by using only pixels within object mask

#### `fashion_mnist_camera.py`
Fashion-MNIST classification using custom CNN:
- 10-class fashion item classification
- Real-time camera feed processing
- Classes: T-shirt/top, Trouser, Pullover, Dress, Coat, Sandal, Shirt, Sneaker, Bag, Ankle boot
- Center-crop preprocessing to 28x28 grayscale

### Configuration Files

#### `deepfashion2_garments.yaml`
YOLO dataset configuration for 6 consolidated garment classes:
- Path: `/home/tensi/datasets/deepfashion2_yolo`
- Train/val splits
- Class names: top, outerwear, shorts, trousers, skirt, dress

#### `deepfashion2_full.yaml`
YOLO dataset configuration for all 13 DeepFashion2 categories (unconsolidated).

#### `modanet.yaml`
YOLO dataset configuration for ModaNet:
- 13 classes: bag, belt, boots, footwear, outer, dress, sunglasses, scarf&tie, pants, top, shorts, skirt, headwear
- Path: `/home/tensi/datasets/modanet_yolo3`

#### `object_list.txt`
COCO class names dictionary (80 classes) for reference.

### Data Directory

- `data/FashionMNIST/`: Fashion-MNIST dataset (raw binary files)

### Model Weights

Pre-trained YOLO weights included:
- `yolov8n.pt` - Nano (smallest, fastest)
- `yolov8s.pt` - Small
- `yolov8m.pt` - Medium
- `yolov8l.pt` - Large
- `yolov8x.pt` - Extra Large (most accurate)
- `yolov8x-seg.pt` - Extra Large Segmentation
- `yolo11n.pt` - YOLO11 Nano

### Training Results

Training outputs saved in `runs/detect/`:
- `deepfashion2_garments/`: Training run with garment detection model
- `train2/`: Additional training run with metrics and visualizations
- Contains: `best.pt`, `last.pt`, training curves, confusion matrices

## Color Identification System

The project includes a sophisticated color identification system:

1. **Lab Color Space Conversion**: Converts BGR pixels to Lab color space for perceptually uniform color analysis
2. **Color Classification**: Maps Lab values to color names:
   - Grayscale: white, gray, black
   - Colors: red, orange, yellow, green, blue, purple
3. **Smart Sampling**: Uses central region of bounding boxes/masks to reduce background influence
4. **Visual Feedback**: Color-coded bounding boxes and labels matching detected object colors

## Dependencies

See `requirments.txt` for full list. Key dependencies:
- `ultralytics` (YOLO framework)
- `opencv-python` (computer vision)
- `torch` & `torchvision` (PyTorch)
- `numpy` (numerical operations)
- `matplotlib` (visualization)

## Usage Examples

### Using the GUI Launcher (Recommended)

The easiest way to run any script:

```bash
python gui_launcher.py
```

Select a category, choose a script, and click "Run Script" or double-click to execute.

### Command Line Usage

#### Training a Custom Model

```bash
python train_deepfashion2.py
```

#### Real-time Garment Detection with Colors

```bash
python TENSI_Garment_Identification
```

#### General Object Detection

```bash
python TENSI_Yolo8.py
```

#### Object Detection with Class Filtering

Edit `TENSI_Object_Identification` to set `TARGET_CLASS_NAME`:
```python
TARGET_CLASS_NAME = "person"  # or None for all classes
```

## Dataset Requirements

### DeepFashion2
- Download from Kaggle
- Expected structure: `DeepFashion2/train/` and `DeepFashion2/validation/`
- Run `convert_deepfashion2_to_yolo.py` to convert to YOLO format

### ModaNet
- COCO format annotations
- Run `clean_modanet_coco.py` first, then `convert_modanet.py`
- Use `link_modanet_images.py` to link images

## Camera Configuration

Most scripts use `CAMERA_INDEX = 0` by default. Adjust if needed:
- Linux: Check available cameras with `v4l2-ctl --list-devices`
- Windows: Try indices 0, 1, 2, etc.

## Notes

- Training scripts assume GPU availability (CUDA). Modify `device` parameter for CPU training.
- Some paths are hardcoded to `/home/tensi/datasets/` - adjust for your system.
- Color identification works best with good lighting and clear object boundaries.
- Segmentation-based color detection (`TENSI_Yolo8Seg_Colors`) provides more accurate results than bounding box-based methods.

## Future Improvements

- Support for additional fashion datasets
- Multi-object tracking
- Style classification (casual, formal, etc.)
- Integration with e-commerce applications
- Web interface for real-time detection


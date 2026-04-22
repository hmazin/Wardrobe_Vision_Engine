# How to Run Your Smart Fashion Detection Project

## Quick Start (Easiest Method)

### 1. Setup Environment

**Option A: Using Conda (Recommended)**
```bash
# Navigate to project directory
cd /home/tensi/MyCodes/wardrobe-vision-engine

# Create and activate conda environment
conda env create -f environment.yml
conda activate wardrobe-vision-engine
```

**Option B: Using pip**
```bash
# Install dependencies
pip install -r requirements.txt
```

### 2. Run the GUI Launcher (Recommended)

The easiest way to run any script:

```bash
python gui_launcher.py
```

**What you'll see:**
- A graphical interface with two tabs: "Scripts" and "Models"
- Scripts organized by category:
  - **Real-time Detection**: Camera-based detection applications
  - **Model Training**: Scripts for training custom YOLO models
  - **Data Conversion**: Tools for converting datasets to YOLO format
  - **Utilities**: Helper scripts and utilities

**How to use:**
1. Select a category from the dropdown
2. Click on a script in the list
3. (For detection scripts) Select a model from the model dropdown
4. (Optional) Check "🔴 Record Video" to record your session
5. Click "▶ Run Script" or double-click the script name
6. Press 'q' in the detection window to quit

---

## Running Individual Scripts

### Real-time Detection Scripts

#### 1. Basic YOLO Detection (All COCO Classes)
```bash
python detect_basic.py
```
- Uses: YOLOv8x (default) or model from `YOLO_MODEL_PATH` env var
- Detects: All 80 COCO classes (person, car, dog, etc.)

#### 2. Garment Detection with Colors
```bash
python detect_garment.py
```
- Uses: Custom trained DeepFashion2 model
- Detects: 6 garment classes (top, outerwear, shorts, trousers, skirt, dress)
- Features: Color identification using Lab color space

#### 3. Object Detection with Colors
```bash
python detect_object_colors.py
```
- Uses: YOLOv8x (all COCO classes)
- Features: Color analysis for any detected object

#### 4. Segmentation with Colors
```bash
python detect_segmentation_colors.py
```
- Uses: YOLOv8x-seg (segmentation model)
- Features: More accurate color extraction using segmentation masks

#### 5. Object Detection (Filtered)
```bash
python detect_object.py
```
- Uses: YOLOv8m
- Can filter to show only specific object classes (edit script to change `TARGET_CLASS_NAME`)

#### 6. Custom Trained Model
```bash
python detect_custom.py
```
- Uses: Custom trained model from `YOLO_MODEL_PATH` or default path

#### 7. Fashion-MNIST Classifier
```bash
python fashion_mnist_camera.py
```
- Uses: Custom CNN for Fashion-MNIST classification
- Classes: T-shirt/top, Trouser, Pullover, Dress, Coat, Sandal, Shirt, Sneaker, Bag, Ankle boot

### Training Scripts

#### Train DeepFashion2 Model
```bash
python train_deepfashion2.py
```
- Trains YOLOv8n on DeepFashion2 dataset
- Output: `runs/detect/deepfashion2_garments_dev_py/weights/best.pt`
- **Note**: Requires dataset at `/home/tensi/datasets/deepfashion2_yolo`

### Data Conversion Scripts

#### Convert DeepFashion2 to YOLO Format
```bash
python convert_deepfashion2_to_yolo.py
```
- Converts DeepFashion2 dataset from Kaggle format to YOLO format
- **Note**: Requires dataset at `/home/tensi/datasets/DeepFashion2_kaggle/DeepFashion2`

#### Convert ModaNet to YOLO
```bash
python convert_modanet.py
```

#### Clean ModaNet Annotations
```bash
python clean_modanet_coco.py
```

#### Link ModaNet Images
```bash
python link_modanet_images.py
```

### Utility Scripts

#### Show Model Classes
```bash
python show_classes.py
```
- Displays available classes in YOLOv8x model

#### Convert Videos to Teams Format
```bash
# Convert a single video
python convert_videos_to_teams.py path/to/video.avi

# Convert all videos in recordings directory
python convert_videos_to_teams.py
```

---

## Using Environment Variables

You can configure scripts using environment variables:

### Set Model Path
```bash
export YOLO_MODEL_PATH="/path/to/your/model.pt"
python detect_basic.py
```

### Enable Video Recording
```bash
export RECORD_VIDEO=1
export RECORD_VIDEO_PATH="output.mp4"
python detect_garment.py
```

### Combined
```bash
YOLO_MODEL_PATH="yolov8m.pt" RECORD_VIDEO=1 python detect_object.py
```

---

## Prerequisites

### 1. Python Version
- Python 3.10+ (recommended)

### 2. Camera Setup
Most scripts use camera index 0 by default. If your camera is on a different index:

**Linux:**
```bash
v4l2-ctl --list-devices
```

**Check available cameras:**
- Try indices 0, 1, 2, etc.
- Edit the `CAMERA_INDEX` variable in the script if needed

### 3. Model Files

**Pre-trained models** (should be in project root):
- `yolov8n.pt`, `yolov8s.pt`, `yolov8m.pt`, `yolov8l.pt`, `yolov8x.pt`
- `yolov8x-seg.pt` (for segmentation)
- `yolo11n.pt`

**Custom trained models:**
- Should be in `runs/detect/` subdirectories
- GUI launcher will automatically discover them

### 4. GPU (Optional but Recommended)
- CUDA 12.4 compatible GPU for faster training and inference
- Scripts will fall back to CPU if GPU is not available

---

## Troubleshooting

### Camera Not Working
```bash
# Check camera index
v4l2-ctl --list-devices

# Check permissions
ls -l /dev/video*

# Try different indices (0, 1, 2, etc.)
# Edit CAMERA_INDEX in the script
```

### Model Not Found
- Check model file exists
- Use absolute path or ensure model is in project root
- GUI launcher will show available models in "Models" tab

### Import Errors
```bash
# Install dependencies
pip install -r requirements.txt

# Make sure you're using Python 3.7+
python --version

# Check virtual environment is activated (if using one)
which python
```

### GUI Not Opening
```bash
# Install tkinter (if missing)
# Ubuntu/Debian:
sudo apt-get install python3-tk

# macOS: Usually pre-installed
# Windows: Usually pre-installed
```

### Video Recording Issues
- Make sure ffmpeg is installed for video conversion
- Check disk space for recordings
- Recordings are saved in `recordings/` directory

### CUDA/GPU Issues
If you don't have a GPU or want CPU-only:
```bash
# The scripts will automatically use CPU if GPU is not available
# For training, you can modify device parameter in train_deepfashion2.py:
# device="cpu"  # instead of device=0
```

---

## Example Workflows

### Example 1: Basic Detection
```bash
# Start GUI launcher
python gui_launcher.py

# Or run directly
python detect_basic.py
```

### Example 2: Garment Detection with Recording
```bash
# Using GUI launcher:
# 1. Select "Garment Detection with Colors"
# 2. Select a trained model
# 3. Check "Record Video"
# 4. Click "Run Script"

# Or from command line:
RECORD_VIDEO=1 python detect_garment.py
```

### Example 3: Train a Model
```bash
# Using GUI launcher:
# 1. Go to "Model Training" category
# 2. Select "Train DeepFashion2 Model"
# 3. Click "Run Script"

# Or from command line:
python train_deepfashion2.py
```

---

## Project Structure

```
wardrobe-vision-engine/
├── gui_launcher.py          # Main GUI launcher (START HERE!)
├── detect_*.py              # Detection scripts
├── train_*.py               # Training scripts
├── convert_*.py             # Data conversion scripts
├── *.yaml                   # Dataset configuration files
├── *.pt                     # Pre-trained model weights
├── requirements.txt         # Python dependencies
├── environment.yml          # Conda environment file
├── recordings/              # Video recordings output
├── runs/                    # Training outputs and weights
└── data/                    # Dataset files
```

---

## Tips

1. **Use GUI Launcher**: It's the easiest way to manage models and run scripts
2. **Model Management**: The GUI automatically discovers all `.pt` model files
3. **Video Recording**: All detection scripts support recording via GUI checkbox
4. **Keyboard Shortcut**: Press 'q' in any detection window to quit
5. **Output**: Check the console/output window in GUI launcher for script logs

---

## Need More Help?

- Check `README.md` for detailed documentation
- Review `QUICK_START.md` for quick reference
- Review `CODE_REVIEW.md` for code improvements
- Check script comments for configuration options


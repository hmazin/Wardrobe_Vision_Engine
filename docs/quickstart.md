# Quick Start Guide

## Running the Program

### Method 1: GUI Launcher (Recommended - Easiest Way)

The easiest way to run any script is through the GUI launcher:

```bash
python3 gui_launcher.py
```

or simply:

```bash
python gui_launcher.py
```

**What you'll see:**
- A graphical interface with tabs for "Scripts" and "Models"
- All scripts organized by category:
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
6. View output in the console window
7. Press 'q' in the detection window to quit

---

### Method 2: Run Individual Scripts from Command Line

You can also run scripts directly from the terminal:

#### Basic Object Detection
```bash
python detect_basic.py
```

#### Object Detection with Class Filtering
```bash
python detect_object.py
```
(Edit the script to change `TARGET_CLASS_NAME` if needed)

#### Garment Detection with Colors
```bash
python detect_garment.py
```

#### Object Detection with Color Analysis
```bash
python detect_object_colors.py
```

#### Segmentation with Colors
```bash
python detect_segmentation_colors.py
```

#### Custom Trained Model
```bash
python detect_custom.py
```

#### Fashion-MNIST Classifier
```bash
python fashion_mnist_camera.py
```

#### Show Model Classes
```bash
python show_classes.py
```

#### Training Scripts
```bash
python train_deepfashion2.py
```

---

## Prerequisites

### 1. Setup Conda Environment (Recommended)

**Option A: Create new environment (Recommended)**
```bash
# Create and activate conda environment
conda env create -f environment.yml
conda activate wardrobe-vision-engine
```

**Option B: Use existing environment**
If you have an existing `wardrobe-vision-engine` environment:
```bash
conda activate wardrobe-vision-engine
pip install -r requirements.txt
```

**Option C: Quick setup script**
```bash
./setup_conda_env.sh
conda activate wardrobe-vision-engine
```

For detailed conda setup instructions, see `CONDA_SETUP.md`.

### 2. Install Dependencies (if not using conda)

If you're not using conda, install packages with pip:

```bash
pip install -r requirements.txt
```

or

```bash
pip3 install -r requirements.txt
```

### 3. Camera Setup

Most scripts use camera index 0 by default. If your camera is on a different index:

**Linux:**
```bash
v4l2-ctl --list-devices
```

**Check available cameras:**
- Try indices 0, 1, 2, etc.
- Edit the `CAMERA_INDEX` variable in the script if needed

### 4. Model Files

**Pre-trained models** (should be in project root):
- `yolov8n.pt`, `yolov8s.pt`, `yolov8m.pt`, `yolov8l.pt`, `yolov8x.pt`
- `yolov8x-seg.pt` (for segmentation)
- `yolo11n.pt`

**Custom trained models:**
- Should be in `runs/detect/` subdirectories
- GUI launcher will automatically discover them

---

## Using Environment Variables

Scripts support environment variables for configuration:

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

## Troubleshooting

### Camera Not Working
- Check camera index: `v4l2-ctl --list-devices`
- Try different indices (0, 1, 2, etc.)
- Make sure camera is not being used by another application
- On Linux, check permissions: `ls -l /dev/video*`

### Model Not Found
- Check model file exists
- Use absolute path or ensure model is in project root
- GUI launcher will show available models in "Models" tab

### Import Errors
- Install dependencies: `pip install -r requirements.txt`
- Make sure you're using Python 3.7+
- Check virtual environment is activated (if using one)

### GUI Not Opening
- Make sure tkinter is installed:
  - Ubuntu/Debian: `sudo apt-get install python3-tk`
  - macOS: Usually pre-installed
  - Windows: Usually pre-installed

### Video Recording Issues
- Make sure ffmpeg is installed for video conversion
- Check disk space for recordings
- Recordings are saved in `recordings/` directory

---

## Quick Examples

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

## Tips

1. **Use GUI Launcher**: It's the easiest way to manage models and run scripts
2. **Model Management**: The GUI automatically discovers all `.pt` model files
3. **Video Recording**: All detection scripts support recording via GUI checkbox
4. **Keyboard Shortcut**: Press 'q' in any detection window to quit
5. **Output**: Check the console/output window in GUI launcher for script logs

---

## Need Help?

- Check `README.md` for detailed documentation
- Review `CODE_REVIEW.md` for code improvements
- Check script comments for configuration options


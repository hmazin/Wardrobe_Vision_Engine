# FastSAM Setup and Usage Guide

## Step 1: Install FastSAM

Install the FastSAM package:

```bash
pip install fastsam
```

Or if using conda:

```bash
conda activate wardrobe-vision-engine
pip install fastsam
```

## Step 2: Download FastSAM Model Checkpoint

FastSAM requires a model checkpoint file. Choose one:

- **FastSAM-s.pt** (Small, fastest) - Recommended for real-time video
- **FastSAM-x.pt** (Larger, more accurate)

### Download Options:

**Option A: Direct Download**
1. Visit: https://github.com/CASIA-IVA-Lab/FastSAM
2. Download the checkpoint file from the releases or model zoo
3. Place it in one of these locations:
   - `~/.cache/fastsam/FastSAM-s.pt` (or FastSAM-x.pt)
   - `./models/FastSAM-s.pt`
   - Project root directory: `./FastSAM-s.pt`

**Option B: Using wget (if available)**
```bash
# Create directory
mkdir -p ~/.cache/fastsam
cd ~/.cache/fastsam

# Download FastSAM-s (small, faster)
wget https://github.com/CASIA-IVA-Lab/FastSAM/releases/download/weights/FastSAM-s.pt

# OR download FastSAM-x (larger, more accurate)
wget https://github.com/CASIA-IVA-Lab/FastSAM/releases/download/weights/FastSAM-x.pt
```

## Step 3: Run FastSAM Live Segmentation

### Method 1: From GUI Launcher (Recommended)

1. Open the GUI launcher:
   ```bash
   python gui_launcher.py
   ```

2. In the GUI:
   - Select "FastSAM Live Segmentation" from the script list
   - (Optional) Enter filter text in the top-right filter box (e.g., "red t-shirt", "person", "blue dress")
   - Click "Run Selected Script"

3. The script will:
   - Load the FastSAM model
   - Open your camera
   - Show real-time segmentation with colored masks
   - Filter objects by your text description (if provided)

### Method 2: Direct Command Line

**Without filter (show all objects):**
```bash
python detect_fastsam_live.py
```

**With text filter:**
```bash
FILTER_TEXT="red t-shirt" python detect_fastsam_live.py
```

**With custom model path:**
```bash
FASTSAM_MODEL_PATH="/path/to/FastSAM-s.pt" python detect_fastsam_live.py
```

**With video recording:**
```bash
RECORD_VIDEO=1 RECORD_VIDEO_PATH="output.mp4" python detect_fastsam_live.py
```

**Combined example:**
```bash
FILTER_TEXT="person" RECORD_VIDEO=1 RECORD_VIDEO_PATH="person_segmentation.mp4" python detect_fastsam_live.py
```

## Usage Tips

- **Press 'q'** to quit the video window
- **Filter examples:**
  - `"red t-shirt"` - Shows red t-shirts
  - `"person"` - Shows people
  - `"blue dress"` - Shows blue dresses
  - `"red"` - Shows any red objects
  - Leave empty to show all detected objects

- **Performance:**
  - The script processes every 2nd frame for better performance
  - FastSAM-s is faster but less accurate
  - FastSAM-x is more accurate but slower

## Troubleshooting

**Error: "fastsam is not installed"**
- Solution: Run `pip install fastsam`

**Error: "FastSAM model not found"**
- Solution: Download the model checkpoint and place it in one of the locations mentioned above
- Or set `FASTSAM_MODEL_PATH` environment variable to point to your model file

**Error: "Could not open camera"**
- Solution: Check your camera index (default is 0). Try changing `CAMERA_INDEX` in the script if you have multiple cameras

**Slow performance:**
- Use FastSAM-s instead of FastSAM-x
- Reduce camera resolution in the script
- Increase `FRAME_SKIP` value (currently 2, try 3 or 4)









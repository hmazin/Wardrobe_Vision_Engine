# YOLO Models for Barcode/QR Code Detection

The QR & DataMatrix Detection script now supports YOLO-based detection for improved accuracy. This document provides information on where to find and how to use YOLO models trained for barcode/QR code detection.

## How It Works

The script uses a hybrid approach:
1. **Primary**: YOLO model (if provided) - Best accuracy and performance
2. **Fallback**: OpenCV/pyzbar - Works without a YOLO model

## Using a YOLO Model

### Option 1: Assign Model via GUI
1. Open the GUI launcher
2. Go to the "Models" tab
3. Find "detect_qr_datamatrix.py" in the script list
4. Assign a YOLO model trained on barcode/QR code datasets
5. The model path will be automatically passed to the script

### Option 2: Set Environment Variable
```bash
export YOLO_MODEL_PATH="/path/to/your/barcode_model.pt"
python detect_qr_datamatrix.py
```

### Option 3: Place Model in Project Directory
Place a model file with one of these names in the project root:
- `yolov8s-barcode.pt`
- `barcode_detection.pt`
- `qr_barcode_detector.pt`

## Where to Find Pre-trained Models

### 1. HuggingFace Models
- **YOLOv8s-Barcode-Detection**: https://huggingface.co/Piero2411/YOLOV8s-Barcode-Detection
  - Trained on barcode and QR code datasets
  - Supports multiple barcode types

### 2. Roboflow Universe
- Search for "barcode detection" or "QR code detection" models
- Many community-trained models available
- URL: https://universe.roboflow.com

### 3. GitHub Repositories
- **YOLOv8-QR**: https://github.com/Code-of-Liujie/YOLOv8-QR
  - Specifically for QR code detection
- **QRDet**: https://github.com/Eric-Canas/qrdet
  - YOLOv8-based QR code detector

### 4. Custom Training
If you need a model for specific barcode types or conditions:
1. Collect or find a dataset of barcodes/QR codes
2. Annotate the dataset in YOLO format
3. Train using Ultralytics YOLO
4. Use the trained model with this script

## Model Class Names

The script automatically maps YOLO class names to code types:
- **QR Codes**: Classes containing "qr" or "qrcode" in the name
- **DataMatrix**: Classes containing "datamatrix" or "data-matrix" in the name
- **Barcodes**: All other classes (CODE128, EAN13, etc.)

## Expected Model Format

The model should be a `.pt` file compatible with Ultralytics YOLO:
- YOLOv5, YOLOv8, or YOLOv11 format
- Trained on barcode/QR code detection datasets
- Outputs bounding boxes with class labels

## Troubleshooting

### Model Not Loading
- Ensure `ultralytics` is installed: `pip install ultralytics`
- Check that the model file path is correct
- Verify the model is a valid YOLO `.pt` file

### No Detections
- Try different lighting conditions
- Ensure codes are clearly visible and not too small
- Check that the model classes match expected code types
- The script will fall back to OpenCV/pyzbar if YOLO fails

### Performance Issues
- Use smaller YOLO models (e.g., YOLOv8n, YOLOv8s) for faster inference
- Larger models (YOLOv8m, YOLOv8l, YOLOv8x) provide better accuracy but are slower

## Example Usage

```python
# With YOLO model
export YOLO_MODEL_PATH="yolov8s-barcode.pt"
python detect_qr_datamatrix.py

# Without YOLO model (uses OpenCV/pyzbar fallback)
python detect_qr_datamatrix.py
```

## Notes

- The script will automatically use OpenCV/pyzbar as fallback if no YOLO model is provided
- Multiple detection methods can work together for better coverage
- Frame counter and status indicators show which detection methods are active




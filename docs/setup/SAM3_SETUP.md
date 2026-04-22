# SAM3 Setup Instructions

SAM3 (Segment Anything Model 3) is a newer version from Meta that can understand text prompts directly, without needing YOLO or other object detectors.

## Installation

SAM3 has been cloned to the `sam3/` directory and installed. The following dependencies have been installed:
- `sam3` (editable install from local directory)
- `decord` (for video processing)
- `pycocotools` (for COCO format support)
- `numpy>=1.26.2,<1.27` (required by SAM3)

## Getting Model Checkpoints

⚠️ **Important**: SAM3 requires model checkpoints from Hugging Face. You need to:

1. **Request Access**: 
   - Go to https://huggingface.co/facebook/sam3
   - Request access to the model repository
   - Wait for approval (usually quick)

2. **Authenticate with Hugging Face**:
   ```bash
   pip install huggingface_hub
   huggingface-cli login
   ```
   - Enter your Hugging Face access token when prompted
   - You can generate a token at: https://huggingface.co/settings/tokens
   - **Token type**: You only need a **READ** token (not write). This is sufficient for downloading model checkpoints.

3. **Download Checkpoints** (automatic):
   - The checkpoints will be downloaded automatically on first use
   - They will be cached in `~/.cache/huggingface/`

## Usage

### Via GUI Launcher:
1. Open GUI launcher: `python gui_launcher.py`
2. Select "SAM3 Text Segmentation (Pure Text)"
3. Enter your text prompt in the filter field (e.g., "red t-shirt", "person", "shoe")
4. Click "Run Script"

### Via Command Line:
```bash
# With text prompt
FILTER_TEXT="red t-shirt" python detect_sam3_text.py

# Or run and it will prompt you
python detect_sam3_text.py
```

## Differences from SAM/SAM2

- **Direct Text Understanding**: SAM3 can understand text prompts directly, no YOLO needed
- **Open Vocabulary**: Can handle a much larger set of text prompts (270K+ concepts)
- **Better Discrimination**: Can distinguish between similar prompts (e.g., "player in white" vs "player in red")

## Troubleshooting

If you get errors about missing checkpoints:
1. Make sure you've requested access: https://huggingface.co/facebook/sam3
2. Authenticate: `huggingface-cli login`
3. The model will download automatically on first use

If you get import errors:
```bash
cd sam3
pip install -e .
pip install decord pycocotools
```

## Notes

- SAM3 requires PyTorch 2.7+ and CUDA 12.6+ (you have PyTorch 2.9.1, which should work)
- The model is larger than SAM/SAM2, so it may use more GPU memory
- First inference may be slower as the model loads


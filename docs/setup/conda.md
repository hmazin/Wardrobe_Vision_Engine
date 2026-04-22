# Conda Environment Setup Guide

## Current Status

✅ Conda is installed (version 25.3.1)  
⚠️ Currently in `base` environment  
⚠️ No project-specific conda environment detected  
⚠️ Packages not installed in current environment  

## Setup Instructions

### Option 1: Create New Environment from environment.yml (Recommended)

This will create a new conda environment with all dependencies:

```bash
# Navigate to project directory
cd /home/tensi/MyCodes/wardrobe-vision-engine

# Create environment from environment.yml
conda env create -f environment.yml

# Activate the environment
conda activate wardrobe-vision-engine
```

### Option 2: Create Environment Manually

If you prefer to create the environment step by step:

```bash
# Create new conda environment with Python 3.10
conda create -n wardrobe-vision-engine python=3.10 -y

# Activate the environment
conda activate wardrobe-vision-engine

# Install PyTorch with CUDA support (if you have GPU)
conda install pytorch torchvision pytorch-cuda=12.4 -c pytorch -c nvidia -y

# Install other conda packages
conda install numpy matplotlib pillow pyyaml scipy -c conda-forge -y

# Install remaining packages via pip
pip install -r requirements.txt
```

### Option 3: Use Existing Environment

If you want to use an existing `wardrobe-vision-engine` environment:

```bash
# Activate existing environment
conda activate wardrobe-vision-engine

# Install/update packages
pip install -r requirements.txt
```

## Verify Installation

After setting up the environment, verify everything is installed:

```bash
# Activate environment
conda activate wardrobe-vision-engine

# Check Python version
python --version

# Verify key packages
python -c "import torch; print(f'PyTorch: {torch.__version__}')"
python -c "import cv2; print(f'OpenCV: {cv2.__version__}')"
python -c "import ultralytics; print(f'Ultralytics: {ultralytics.__version__}')"
python -c "import numpy; print(f'NumPy: {numpy.__version__}')"
```

## Running the Program

Once the environment is activated:

```bash
# Make sure environment is active (you should see it in your prompt)
conda activate wardrobe-vision-engine

# Run GUI launcher
python gui_launcher.py

# Or run individual scripts
python detect_basic.py
```

## Managing the Environment

### List all environments
```bash
conda env list
```

### Deactivate environment
```bash
conda deactivate
```

### Remove environment (if needed)
```bash
conda env remove -n wardrobe-vision-engine
```

### Export current environment
```bash
conda env export > environment.yml
```

### Update environment
```bash
conda activate wardrobe-vision-engine
conda env update -f environment.yml --prune
```

## Troubleshooting

### CUDA/GPU Issues

If you don't have a GPU or want CPU-only version:

```bash
# Create environment without CUDA
conda create -n wardrobe-vision-engine python=3.10 -y
conda activate wardrobe-vision-engine
conda install pytorch torchvision cpuonly -c pytorch -y
pip install -r requirements.txt
```

### Package Conflicts

If you encounter package conflicts:

```bash
# Try updating conda first
conda update conda

# Then recreate environment
conda env remove -n wardrobe-vision-engine
conda env create -f environment.yml
```

### Environment Not Activating

Make sure conda is initialized in your shell:

```bash
# For bash
conda init bash
source ~/.bashrc

# For zsh
conda init zsh
source ~/.zshrc
```

## Recommended Workflow

1. **Always activate the environment before working:**
   ```bash
   conda activate wardrobe-vision-engine
   ```

2. **Check you're in the right environment:**
   ```bash
   conda info --envs  # Should show * next to wardrobe-vision-engine
   which python       # Should point to conda environment
   ```

3. **Install new packages in the environment:**
   ```bash
   conda activate wardrobe-vision-engine
   pip install new-package
   # Or update environment.yml and recreate
   ```

## Quick Setup Script

You can also create a setup script:

```bash
#!/bin/bash
# setup_env.sh

echo "Creating conda environment..."
conda env create -f environment.yml

echo "Activating environment..."
conda activate wardrobe-vision-engine

echo "Verifying installation..."
python -c "import torch, cv2, ultralytics; print('✅ All packages installed!')"

echo "Setup complete! Run: conda activate wardrobe-vision-engine"
```

Make it executable and run:
```bash
chmod +x setup_env.sh
./setup_env.sh
```






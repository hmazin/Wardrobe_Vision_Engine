# Renaming Project to TENSI_Garment_Identification

All files have been updated to use the new name `TENSI_Garment_Identification`. Follow these steps to complete the rename:

## Step 1: Rename the Folder

```bash
# Navigate to the parent directory
cd /home/tensi/MyCodes

# Rename the folder
mv smart-fashion-detection TENSI_Garment_Identification

# Navigate into the renamed folder
cd TENSI_Garment_Identification
```

## Step 2: Create the Conda Environment

```bash
# Create the environment from environment.yml
conda env create -f environment.yml

# Activate the environment
conda activate TENSI_Garment_Identification
```

## Step 3: Verify Installation

```bash
# Check you're in the right environment
conda info --envs  # Should show * next to TENSI_Garment_Identification

# Verify packages
python -c "import torch, cv2, ultralytics; print('✅ All packages installed!')"
```

## Step 4: Run the Program

```bash
# Make sure environment is activated
conda activate TENSI_Garment_Identification

# Run the GUI launcher
python gui_launcher.py
```

## What Was Updated

All references have been updated in:
- ✅ `environment.yml` - Environment name
- ✅ `setup_conda_env.sh` - Script environment variable
- ✅ `RUN_INSTRUCTIONS.md` - All documentation
- ✅ `QUICK_START.md` - Quick start guide
- ✅ `CONDA_SETUP.md` - Conda setup instructions
- ✅ `ENVIRONMENT_STATUS.md` - Environment status
- ✅ `detect_custom.py` - Hardcoded path updated

## Notes

- The folder path is now: `/home/tensi/MyCodes/TENSI_Garment_Identification`
- The conda environment name is: `TENSI_Garment_Identification`
- All documentation now references the new names
- After renaming, you may need to update any hardcoded paths in scripts that reference the old folder name

## Quick Commands

```bash
# Rename folder
cd /home/tensi/MyCodes && mv smart-fashion-detection TENSI_Garment_Identification

# Create environment
cd TENSI_Garment_Identification
conda env create -f environment.yml
conda activate TENSI_Garment_Identification

# Run program
python gui_launcher.py
```


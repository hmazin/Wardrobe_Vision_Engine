#!/bin/bash
# Setup script for conda environment

set -e  # Exit on error

ENV_NAME="wardrobe-vision-engine"
PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

echo "========================================="
echo "Conda Environment Setup"
echo "========================================="
echo ""

# Check if conda is installed
if ! command -v conda &> /dev/null; then
    echo "❌ Error: conda is not installed or not in PATH"
    exit 1
fi

echo "✅ Conda found: $(conda --version)"
echo ""

# Check if environment already exists
if conda env list | grep -q "^${ENV_NAME} "; then
    echo "⚠️  Environment '${ENV_NAME}' already exists"
    read -p "Do you want to remove and recreate it? (y/N): " -n 1 -r
    echo
    if [[ $REPLY =~ ^[Yy]$ ]]; then
        echo "Removing existing environment..."
        conda env remove -n "${ENV_NAME}" -y
    else
        echo "Using existing environment. Activate with: conda activate ${ENV_NAME}"
        exit 0
    fi
fi

# Create environment from environment.yml
echo "Creating conda environment '${ENV_NAME}'..."
if [ -f "${PROJECT_DIR}/environment.yml" ]; then
    conda env create -f "${PROJECT_DIR}/environment.yml"
else
    echo "❌ Error: environment.yml not found in ${PROJECT_DIR}"
    exit 1
fi

echo ""
echo "========================================="
echo "✅ Environment created successfully!"
echo "========================================="
echo ""
echo "To activate the environment, run:"
echo "  conda activate ${ENV_NAME}"
echo ""
echo "Then you can run the program:"
echo "  python gui_launcher.py"
echo ""
echo "To verify installation:"
echo "  python -c \"import torch, cv2, ultralytics; print('✅ All packages installed!')\""
echo ""






#!/bin/bash

# Bird Deterrent System - Quick Setup Script

echo "=========================================="
echo "🦅 Bird Deterrent System Setup"
echo "=========================================="
echo ""

# Check Python version
echo "Checking Python version..."
python_version=$(python3 --version 2>&1 | awk '{print $2}')
echo "✓ Python $python_version detected"
echo ""

# Create virtual environment
echo "Creating virtual environment..."
python3 -m venv venv
echo "✓ Virtual environment created"
echo ""

# Activate virtual environment
echo "Activating virtual environment..."
source venv/bin/activate
echo "✓ Virtual environment activated"
echo ""

# Upgrade pip
echo "Upgrading pip..."
pip install --upgrade pip -q
echo "✓ pip upgraded"
echo ""

# Install dependencies
echo "Installing dependencies (this may take a few minutes)..."
pip install -r requirements.txt -q
echo "✓ Dependencies installed"
echo ""

# Create project directories
echo "Creating project directories..."
mkdir -p test_data/images
mkdir -p test_data/audio
mkdir -p test_data/videos
mkdir -p sounds
echo "✓ Directories created"
echo ""

# Check ffmpeg
echo "Checking ffmpeg installation..."
if command -v ffmpeg &> /dev/null; then
    echo "✓ ffmpeg is installed"
else
    echo "⚠ ffmpeg not found. Install it for video processing:"
    echo "  - Linux: sudo apt-get install ffmpeg"
    echo "  - macOS: brew install ffmpeg"
    echo "  - Windows: Download from ffmpeg.org"
fi
echo ""

echo "=========================================="
echo "✅ Setup Complete!"
echo "=========================================="
echo ""
echo "Next steps:"
echo "  1. Activate environment: source venv/bin/activate"
echo "  2. Run system: python bird_deterrent_system.py"
echo "  3. Add test files to test_data/ directories"
echo ""
echo "For your first run:"
echo "  - Choose Option 1 to train the model"
echo "  - Or provide path to existing model"
echo ""

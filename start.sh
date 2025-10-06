#!/bin/bash

# Smart Waste Classification System - Quick Start Script
# Author: Rizqullah

echo "🚀 Smart Waste Classification System - Quick Start"
echo "================================================="

# Check if virtual environment exists
if [ ! -d ".venv" ]; then
    echo "❌ Virtual environment not found. Creating one..."
    python -m venv .venv
fi

# Activate virtual environment
echo "🔧 Activating virtual environment..."
source .venv/bin/activate

# Check if packages are installed
echo "📦 Checking dependencies..."
if ! python -c "import torch, ultralytics, cv2, streamlit" 2>/dev/null; then
    echo "📥 Installing dependencies..."
    pip install -r requirements.txt
else
    echo "✅ All dependencies are installed"
fi

# Check CUDA
echo "🔍 Checking CUDA support..."
python -c "
import torch
if torch.cuda.is_available():
    print(f'✅ CUDA available: {torch.cuda.get_device_name(0)}')
else:
    print('⚠️  CUDA not available, using CPU')
"

# Check if model is trained
if [ -f "models/resnet_waste_classifier_best.pth" ]; then
    echo "✅ ResNet model found"
else
    echo "⚠️  ResNet model not found"
    echo "📝 To train the model, run: python train_resnet.py"
fi

# Check if dataset is processed
if [ -d "data/split/train" ]; then
    echo "✅ Dataset processed and ready"
else
    echo "⚠️  Dataset not processed"
    echo "📝 To process dataset, run: python scripts/merge_and_split.py"
fi

echo ""
echo "🎯 Available Commands:"
echo "  python train_resnet.py              - Train ResNet classifier"
echo "  python realtime_detect_classify.py  - Start real-time detection"
echo "  streamlit run app.py                - Launch web interface"
echo "  python test_cuda.py                 - Test CUDA support"
echo ""
echo "🌐 To start the web interface:"
echo "  streamlit run app.py"
echo ""

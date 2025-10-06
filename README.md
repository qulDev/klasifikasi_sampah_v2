# 🗑️ Smart Waste Classification System

![Python](https://img.shields.io/badge/Python-3.8+-blue.svg)
![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-red.svg)
![CUDA](https://img.shields.io/badge/CUDA-12.1-green.svg)
![YOLOv8](https://img.shields.io/badge/YOLOv8-Ultralytics-orange.svg)
![License](https://img.shields.io/badge/License-MIT-yellow.svg)

Sistem klasifikasi sampah berbasis AI yang menggabungkan **YOLOv8** untuk deteksi objek dan **ResNet50** untuk klasifikasi sampah real-time dengan akurasi tinggi.

## 🎯 Overview

Smart Waste Classification System adalah aplikasi AI canggih yang dapat:
- 🔍 **Mendeteksi objek** dalam gambar/video menggunakan YOLOv8
- 🧠 **Mengklasifikasi sampah** ke dalam 9 kategori menggunakan ResNet50 custom-trained
- ⚡ **Real-time processing** dengan GPU acceleration (RTX 4050 optimized)
- 🌐 **Web interface** yang user-friendly menggunakan Streamlit
- 📊 **Analytics dashboard** dengan visualisasi performa model

## 🏆 Performance Results

| Metric | Value |
|--------|-------|
| **Test Accuracy** | **97.52%** |
| **Best Validation Accuracy** | **97.67%** |
| **Training Time** | 26.8 minutes (RTX 4050) |
| **Inference Speed** | 20-30 FPS (GPU) |
| **Model Size** | ~100MB (ResNet50) |

### Per-Category Performance
| Kategori | F1-Score | Precision | Recall |
|----------|----------|-----------|--------|
| 🗄️ Cardboard | 96% | 99% | 94% |
| 🥃 Glass | 97% | 96% | 98% |
| 🔋 Hazardous | 98% | 98% | 99% |
| 🥫 Metal | 93% | 93% | 93% |
| 🥬 Organic | **99%** | 98% | 100% |
| 📰 Paper | 97% | 95% | 98% |
| 🍶 Plastic | 96% | 96% | 96% |
| 👕 Textile | **100%** | 100% | 99% |
| 🗑️ General Waste | 92% | 94% | 89% |

## 🗂️ Waste Categories

Sistem mengklasifikasi sampah ke dalam 9 kategori utama:

| Kategori | Deskripsi | Contoh | Disposal |
|----------|-----------|--------|----------|
| 🗄️ **Cardboard** | Material kemasan karton | Kotak, tube, kemasan | Recycle bin (biru) |
| 🥃 **Glass** | Wadah kaca dan botol | Botol, jar, gelas | Glass recycling |
| 🥫 **Metal** | Item logam recyclable | Kaleng, foil, wadah logam | Metal recycling |
| 📰 **Paper** | Produk kertas | Koran, majalah, dokumen | Recycle bin (biru) |
| 🍶 **Plastic** | Item plastik | Botol, wadah, kantong | Recycle bin (kuning) |
| 🥬 **Organic** | Sampah organik biodegradable | Sisa makanan, limbah taman | Compost bin (coklat) |
| 👕 **Textile** | Material kain dan pakaian | Baju, sepatu, kain | Textile recycling |
| 🔋 **Hazardous** | Limbah berbahaya | Baterai, kimia, elektronik | Fasilitas khusus |
| 🗑️ **General Waste** | Sampah umum non-recyclable | Material campuran | General bin (hitam) |

## 📊 Dataset Statistics

- **Total Images**: 18,042
- **Training Set**: 12,624 images (70%)
- **Validation Set**: 3,604 images (20%)  
- **Test Set**: 1,814 images (10%)
- **Data Sources**: Kaggle Garbage Classification + TrashNet

### Dataset Distribution
```
📈 Class Distribution:
├── textile: 7,302 images (40.5%) - Largest class
├── glass: 2,512 images (13.9%)
├── paper: 1,644 images (9.1%)
├── plastic: 1,347 images (7.5%)
├── cardboard: 1,294 images (7.2%)
├── metal: 1,179 images (6.5%)
├── organic: 985 images (5.5%)
├── hazardous: 945 images (5.2%)
└── general_waste: 834 images (4.6%) - Smallest class
```

## 🚀 Quick Start

### Prerequisites
- Python 3.8+
- NVIDIA GPU with CUDA support (RTX 4050+ recommended)
- 8GB+ RAM
- 5GB+ storage space

### Installation

1. **Clone repository:**
   ```bash
   git clone <repository-url>
   cd klasifikasi_sampah_v2
   ```

2. **Setup virtual environment:**
   ```bash
   python -m venv .venv
   source .venv/bin/activate  # Linux/Mac
   # .venv\Scripts\activate   # Windows
   ```

3. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

4. **Quick system check:**
   ```bash
   python test_cuda.py
   python test_system.py
   ```

### Usage Options

#### 🌐 Web Interface (Recommended)
```bash
streamlit run app.py
```
- Upload images for classification
- View training analytics
- Access waste disposal guide
- Interactive dashboard

#### 🎥 Real-time Detection
```bash
# Improved detection (recommended)
python improved_detection.py

# Waste-focused detection  
python waste_focused_detection.py

# Standard detection
python realtime_detect_classify.py
```

#### 🧠 Model Training
```bash
# Process dataset
python scripts/merge_and_split.py

# Train ResNet model
python train_resnet.py
```

## 📁 Project Structure

```
klasifikasi_sampah_v2/
├── 📄 README.md                           # Project documentation
├── 📄 requirements.txt                    # Dependencies
├── 🚀 start.sh                           # Quick start script
├── 🧪 test_cuda.py                       # CUDA testing
├── 🧪 test_system.py                     # System testing
├── 🧠 train_resnet.py                    # Model training
├── 🎥 realtime_detect_classify.py        # Standard real-time
├── 🎥 improved_detection.py              # Improved real-time
├── 🎥 waste_focused_detection.py         # Waste-focused detection
├── 🌐 app.py                             # Streamlit web app
├── 🚀 launch.py                          # Application launcher
├── 📁 scripts/
│   └── 🔄 merge_and_split.py             # Dataset processing
├── 📁 dataset/
│   └── 📁 raw/                           # Original datasets
│       ├── 📁 kaggle/
│       └── 📁 trashnet/
├── 📁 data/
│   └── 📁 split/                         # Processed datasets
│       ├── 📁 train/
│       ├── 📁 val/
│       └── 📁 test/
├── 📁 models/                            # Trained models
│   └── resnet_waste_classifier_best.pth
├── 📁 outputs/                           # Training outputs
│   ├── training_history.png
│   ├── confusion_matrix.png
│   ├── training_results.json
│   └── 📁 session_stats/
└── 📄 Documentation/
    ├── REALTIME_GUIDE.md
    ├── API_REFERENCE.md
    └── DEPLOYMENT_GUIDE.md
```

## 🛠️ Technology Stack

| Component | Technology | Purpose |
|-----------|------------|---------|
| 🔍 **Object Detection** | YOLOv8 (Ultralytics) | Real-time object detection |
| 🧠 **Classification** | ResNet50 (PyTorch) | Waste type classification |
| ⚡ **Acceleration** | CUDA 12.1 | GPU computation |
| 🌐 **Web Interface** | Streamlit | User-friendly web app |
| 👁️ **Computer Vision** | OpenCV | Image processing |
| 📊 **Visualization** | Matplotlib, Seaborn | Charts and graphs |
| 🔢 **Data Processing** | NumPy, Pandas | Data manipulation |
| 🚀 **Model Serving** | PyTorch, Ultralytics | Model inference |

## 🎮 Real-time Detection Modes

### 1. **Improved Detection** (Recommended)
```bash
python improved_detection.py
```
**Features:**
- ✅ Compact UI (80px status bar)
- ✅ Lenient detection settings
- ✅ Zone + All Frame toggle
- ✅ Debug output
- ✅ Better object recognition

**Controls:**
- `Q` - Quit
- `R` - Reset statistics
- `SPACE` - Force processing
- `T` - Toggle detection mode
- `+/-` - Adjust interval

### 2. **Waste-Focused Detection**
```bash
python waste_focused_detection.py
```
**Features:**
- 🚫 No face detection
- 🎯 Hand-held object focus
- 📏 Size filtering
- 🎯 Detection zone optimization

### 3. **Standard Detection**
```bash
python realtime_detect_classify.py
```
**Features:**
- 🔄 Background processing
- 📊 Real-time statistics
- ⚡ GPU optimization

## 📊 Web Interface Features

Access via: `http://localhost:8501`

### 🏠 Home Page
- System overview
- Model information  
- Performance metrics
- Quick start guide

### 📸 Image Classification
- Drag & drop image upload
- Real-time classification
- Disposal guidance
- Confidence scores

### 📊 Training Analytics
- Training/validation curves
- Dataset distribution
- Confusion matrix
- Performance metrics

### ♻️ Waste Guide
- Disposal instructions
- Category descriptions
- Environmental tips
- Best practices

### ℹ️ About
- Technical details
- Model architecture
- Dataset information
- Credits

## 🔧 Configuration

### Model Parameters
```python
# Training configuration
BATCH_SIZE = 32
LEARNING_RATE = 0.001
NUM_EPOCHS = 20
CONFIDENCE_THRESHOLD = 0.25
PROCESSING_INTERVAL = 1.0
```

### Hardware Requirements

| Component | Minimum | Recommended | Optimal |
|-----------|---------|-------------|---------|
| **RAM** | 4GB | 8GB | 16GB+ |
| **GPU** | CPU only | GTX 1660 | RTX 4050+ |
| **Storage** | 2GB | 5GB | 10GB+ |
| **CUDA** | Optional | 11.0+ | 12.1+ |

## 📈 Performance Optimization

### For RTX 4050:
- ✅ Batch size: 32
- ✅ Processing interval: 1.0s
- ✅ Confidence threshold: 0.25
- ✅ Mixed precision training

### For Lower-end GPUs:
- 📉 Batch size: 16
- 📉 Processing interval: 2.0s
- 📉 Confidence threshold: 0.3

### For CPU-only:
- 💻 Batch size: 8
- 💻 Processing interval: 3.0s
- 💻 Disable CUDA features

## 🚨 Troubleshooting

### Common Issues

#### CUDA Not Detected
```bash
# Check CUDA installation
nvidia-smi
python test_cuda.py

# Reinstall PyTorch with CUDA
pip uninstall torch torchvision torchaudio
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
```

#### Camera Not Working
```bash
# Check camera permissions
ls /dev/video*

# Try different camera IDs
python improved_detection.py  # Edit camera_id parameter
```

#### Low Detection Accuracy
- ✅ Improve lighting conditions
- ✅ Use appropriate distance (30-100cm)
- ✅ Ensure objects are clearly visible
- ✅ Toggle to "All Frame" mode

#### Memory Errors
- 📉 Reduce batch size in training
- 📉 Increase processing interval
- 💻 Close other GPU applications

### Performance Issues

#### Low FPS
```bash
# Monitor GPU usage
nvidia-smi

# Optimize settings
# - Increase processing interval
# - Reduce confidence threshold
# - Use smaller model variant
```

#### High Memory Usage
```bash
# Monitor memory
python -c "import torch; print(torch.cuda.memory_summary())"

# Solutions:
# - Reduce batch size
# - Clear GPU cache
# - Restart application
```

## 🔬 Advanced Usage

### Custom Training
```python
# Modify training parameters
python train_resnet.py --epochs 30 --batch-size 16 --lr 0.0005

# Use custom dataset
python scripts/merge_and_split.py --custom-path /path/to/dataset
```

### API Integration
```python
from realtime_detect_classify import WasteClassifier

# Initialize classifier
classifier = WasteClassifier('models/resnet_waste_classifier_best.pth')

# Classify image
result, confidence = classifier.classify_crop(image)
```

### Batch Processing
```python
# Process multiple images
python scripts/batch_classify.py --input-dir /path/to/images --output-dir /path/to/results
```

## 📊 Monitoring & Logging

### Session Statistics
- Automatic saving to `outputs/session_stats/`
- JSON format for analysis
- Includes FPS, detection counts, timestamps

### Training Logs
- Training/validation curves
- Model checkpoints
- Confusion matrices
- Performance metrics

### System Monitoring
```bash
# Real-time system monitoring
python test_system.py

# Check model performance
python evaluate_model.py
```

## 🤝 Contributing

### Development Setup
```bash
# Install development dependencies
pip install -r requirements-dev.txt

# Run tests
python -m pytest tests/

# Code formatting
black . --line-length 88
flake8 .
```

### Adding New Features
1. Fork repository
2. Create feature branch
3. Implement changes
4. Add tests
5. Submit pull request

### Dataset Contribution
- Follow dataset structure guidelines
- Ensure proper labeling
- Include metadata
- Test with existing pipeline

## 📋 Roadmap

### Version 2.0 (Current)
- ✅ YOLOv8 + ResNet50 integration
- ✅ Real-time detection
- ✅ Web interface
- ✅ GPU optimization

### Version 2.1 (Planned)
- 🔄 Mobile app support
- 🔄 Cloud deployment
- 🔄 API endpoints
- 🔄 Multi-language support

### Version 3.0 (Future)
- 🚀 Edge device deployment
- 🚀 Federated learning
- 🚀 IoT integration
- 🚀 Advanced analytics

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## 👨‍💻 Author

**Rizqullah** - AI/ML Engineer  
- 🎓 Specialized in computer vision and deep learning
- 💻 Focus on real-time AI applications
- 🌱 Environmental technology enthusiast

## 🙏 Acknowledgments

- **Ultralytics** for YOLOv8 framework
- **PyTorch** team for deep learning platform  
- **Kaggle** and **TrashNet** for datasets
- **Streamlit** for web framework
- **OpenCV** for computer vision tools

## 📞 Support

### Documentation
- 📖 [Real-time Detection Guide](REALTIME_GUIDE.md)
- 📖 [API Reference](API_REFERENCE.md)
- 📖 [Deployment Guide](DEPLOYMENT_GUIDE.md)

### Community
- 💬 [Issues](https://github.com/username/repo/issues)
- 💬 [Discussions](https://github.com/username/repo/discussions)
- 💬 [Wiki](https://github.com/username/repo/wiki)

### Contact
- 📧 Email: support@wastedetection.ai
- 🐦 Twitter: @wastedetectionai
- 💼 LinkedIn: linkedin.com/in/rizqullah-ai

---

## 🌍 Environmental Impact

This project contributes to:
- ♻️ **Waste Reduction**: Proper classification leads to better recycling
- 🌱 **Sustainability**: AI-powered environmental solutions
- 📊 **Data-driven Decisions**: Analytics for waste management
- 🎓 **Education**: Public awareness about waste classification

**Together, let's build a smarter future for waste management!** 🌍♻️

---

*Last updated: October 6, 2025*

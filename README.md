# 🗑️ Smart Waste Classification System

![Python](https://img.shields.io/badge/Python-3.8+-blue.svg)
![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-red.svg)
![CUDA](https://img.shields.io/badge/CUDA-12.1-green.svg)
![License](https://img.shields.io/badge/License-MIT-yellow.svg)

An AI-powered waste classification system that combines **YOLOv8** object detection with **ResNet50** classification to identify and categorize different types of waste materials in real-time.

## 🎯 Features

- **🔍 Real-time Object Detection**: Uses YOLOv8 to detect objects in images/video
- **🧠 Intelligent Classification**: Custom-trained ResNet50 classifies waste into 9 categories
- **⚡ GPU Acceleration**: Optimized for NVIDIA RTX 4050 and other CUDA-compatible GPUs
- **🌐 Web Interface**: Beautiful Streamlit-based web application
- **📊 Analytics Dashboard**: Training metrics and model performance visualization
- **♻️ Disposal Guidance**: Provides proper waste disposal instructions

## 🗂️ Waste Categories

The system classifies waste into 9 main categories:

| Category | Color | Description | Examples |
|----------|-------|-------------|----------|
| 🗄️ **Cardboard** | Brown | Recyclable packaging | Boxes, tubes, packaging |
| 🥃 **Glass** | Cyan | Glass containers | Bottles, jars, containers |
| 🥫 **Metal** | Silver | Metal items | Cans, foil, containers |
| 📰 **Paper** | White | Paper products | Newspapers, magazines, documents |
| 🍶 **Plastic** | Red | Plastic containers | Bottles, bags, containers |
| 🥬 **Organic** | Green | Biodegradable waste | Food scraps, garden waste |
| 👕 **Textile** | Magenta | Fabric materials | Clothes, shoes, fabric |
| 🔋 **Hazardous** | Blue | Dangerous waste | Batteries, chemicals, electronics |
| 🗑️ **General Waste** | Gray | Non-recyclable items | Mixed materials, contaminated items |

## 📊 Dataset Statistics

- **Total Images**: 18,042
- **Training Set**: 12,624 images (70%)
- **Validation Set**: 3,604 images (20%)
- **Test Set**: 1,814 images (10%)
- **Sources**: Kaggle Garbage Classification + TrashNet datasets

## 🚀 Quick Start

### Prerequisites

- Python 3.8+
- NVIDIA GPU with CUDA support (recommended)
- 8GB+ RAM
- 5GB+ storage space

### Installation

1. **Clone and navigate to the project:**
   ```bash
   cd /path/to/klasifikasi_sampah_v2
   ```

2. **Run the quick start script:**
   ```bash
   ./start.sh
   ```

3. **Or manually activate environment:**
   ```bash
   source .venv/bin/activate
   pip install -r requirements.txt
   ```

### Usage

#### 🧠 Train the Model
```bash
python train_resnet.py
```

#### 🎥 Real-time Detection
```bash
python realtime_detect_classify.py
```

#### 🌐 Web Interface
```bash
streamlit run app.py
```

#### 🔧 Test CUDA Support
```bash
python test_cuda.py
```

## 📁 Project Structure

```
klasifikasi_sampah_v2/
├── 📄 README.md                    # Project documentation
├── 📄 requirements.txt             # Python dependencies
├── 🚀 start.sh                     # Quick start script
├── 🧪 test_cuda.py                 # CUDA testing
├── 🧠 train_resnet.py              # ResNet training
├── 🎥 realtime_detect_classify.py  # Real-time detection
├── 🌐 app.py                       # Streamlit web app
├── 📁 scripts/
│   └── 🔄 merge_and_split.py       # Dataset processing
├── 📁 dataset/
│   └── 📁 raw/                     # Original datasets
│       ├── 📁 kaggle/
│       └── 📁 trashnet/
├── 📁 data/
│   └── 📁 split/                   # Processed datasets
│       ├── 📁 train/
│       ├── 📁 val/
│       └── 📁 test/
├── 📁 models/                      # Trained models
├── 📁 outputs/                     # Training outputs
└── 📄 Catatan_Proyek_*.md          # Project notes
```

## 🏆 Model Performance

### Training Results
- **Test Accuracy**: ~85-90% (varies by run)
- **Training Time**: ~20-30 minutes on RTX 4050
- **Model Size**: ResNet50 (~100MB)
- **Inference Speed**: ~30+ FPS on GPU

### Hardware Requirements
- **Minimum**: 4GB RAM, CPU-only
- **Recommended**: 8GB+ RAM, NVIDIA GPU with 4GB+ VRAM
- **Optimal**: 16GB+ RAM, RTX 4050+ GPU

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

## 📖 Usage Examples

### Web Interface
1. Launch the web app: `streamlit run app.py`
2. Navigate to `http://localhost:8501`
3. Upload an image for classification
4. View detection results and disposal guidance

### Real-time Detection
1. Run: `python realtime_detect_classify.py`
2. Point your camera at waste items
3. See real-time classification with bounding boxes
4. Press 'q' to quit, 'r' to reset statistics

### Training Custom Model
1. Prepare your dataset in the correct structure
2. Run: `python scripts/merge_and_split.py`
3. Train: `python train_resnet.py`
4. Monitor training progress and metrics

## 🔧 Configuration

### Adjusting Model Parameters
Edit `train_resnet.py` to modify:
- Learning rate
- Batch size
- Number of epochs
- Model architecture

### Camera Settings
Edit `realtime_detect_classify.py` to adjust:
- Camera resolution
- Detection confidence threshold
- Frame rate

## 🐛 Troubleshooting

### Common Issues

**CUDA not detected:**
```bash
# Check CUDA installation
nvidia-smi
python test_cuda.py
```

**Low memory errors:**
- Reduce batch size in training scripts
- Close other GPU applications

**Camera not working:**
- Check camera permissions
- Try different camera IDs (0, 1, 2...)

**Model not found:**
- Run training first: `python train_resnet.py`
- Check models/ directory

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Test thoroughly
5. Submit a pull request

## 📄 License

This project is licensed under the MIT License - see the LICENSE file for details.

## 👨‍💻 Author

**Rizqullah** - AI/ML Engineer  
Specialized in computer vision and deep learning applications.

## 🙏 Acknowledgments

- **Ultralytics** for YOLOv8
- **PyTorch** team for the framework
- **Kaggle** and **TrashNet** for datasets
- **Streamlit** for the web framework

## 📞 Support

If you encounter any issues or have questions:
1. Check the troubleshooting section
2. Review the project documentation
3. Create an issue on GitHub

---

🌍 **Together, let's build a smarter future for waste management!** ♻️

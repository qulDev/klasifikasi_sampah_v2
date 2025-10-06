# 🔌 API Reference - Smart Waste Classification System

## 📋 Overview

API Reference lengkap untuk Smart Waste Classification System yang mencakup semua class, method, dan function yang tersedia dalam project ini.

## 🧠 Core Classes

### 1. WasteClassifier

**Location**: `realtime_detect_classify.py`

Kelas utama untuk klasifikasi sampah menggunakan ResNet50.

```python
class WasteClassifier:
    def __init__(self, model_path, device='cuda')
```

#### Parameters:
- `model_path` (str): Path ke model ResNet50 yang sudah dilatih
- `device` (str, optional): Device untuk inference ('cuda' atau 'cpu'). Default: 'cuda'

#### Methods:

##### `load_model(model_path)`
Memuat model ResNet50 dari checkpoint.

**Parameters:**
- `model_path` (str): Path ke file model (.pth)

**Returns:** None

##### `classify_crop(crop)`
Mengklasifikasi crop gambar sampah.

**Parameters:**
- `crop` (numpy.ndarray): Image crop untuk diklasifikasi

**Returns:**
- `predicted_class` (str): Nama kelas sampah yang diprediksi
- `confidence_score` (float): Confidence score (0-1)

**Example:**
```python
from realtime_detect_classify import WasteClassifier

classifier = WasteClassifier('models/resnet_waste_classifier_best.pth')
waste_class, confidence = classifier.classify_crop(image_crop)
print(f"Predicted: {waste_class} ({confidence:.3f})")
```

---

### 2. ImprovedWasteDetector

**Location**: `improved_detection.py`

Sistem deteksi sampah real-time yang telah diperbaiki dengan UI kompak dan deteksi yang lebih akurat.

```python
class ImprovedWasteDetector:
    def __init__(self, yolo_model_path="yolov8n.pt", resnet_model_path=None,
                 processing_interval=1.0, confidence_threshold=0.25)
```

#### Parameters:
- `yolo_model_path` (str): Path ke model YOLO. Default: "yolov8n.pt"
- `resnet_model_path` (str, optional): Path ke model ResNet
- `processing_interval` (float): Interval pemrosesan dalam detik. Default: 1.0
- `confidence_threshold` (float): Threshold confidence YOLO. Default: 0.25

#### Key Methods:

##### `run_camera(camera_id=0, window_name="Improved Waste Detection")`
Menjalankan deteksi real-time menggunakan kamera.

**Parameters:**
- `camera_id` (int): ID kamera. Default: 0
- `window_name` (str): Nama window OpenCV

**Keyboard Controls:**
- `Q` - Quit
- `R` - Reset statistics
- `SPACE` - Force processing
- `T` - Toggle detection mode
- `+/-` - Adjust interval

##### `set_detection_zone(frame_shape)`
Mengatur zona deteksi untuk fokus area tertentu.

**Parameters:**
- `frame_shape` (tuple): Shape frame (height, width)

**Returns:**
- `detection_zone` (tuple): Koordinat zona (x1, y1, x2, y2)

---

### 3. RealTimeWasteDetector

**Location**: `realtime_detect_classify.py`

Sistem deteksi real-time standar dengan kombinasi YOLO + ResNet.

```python
class RealTimeWasteDetector:
    def __init__(self, yolo_model_path="yolov8n.pt", resnet_model_path=None)
```

#### Parameters:
- `yolo_model_path` (str): Path ke model YOLO
- `resnet_model_path` (str, optional): Path ke model ResNet

#### Methods:

##### `process_frame(frame)`
Memproses satu frame untuk deteksi dan klasifikasi.

**Parameters:**
- `frame` (numpy.ndarray): Frame dari kamera

**Returns:**
- `processed_frame` (numpy.ndarray): Frame yang sudah diproses dengan deteksi

---

## 🎯 Utility Functions

### Training Functions

#### `train_waste_classifier()`
**Location**: `train_resnet.py`

Function utama untuk training model ResNet50.

**Parameters:** None (konfigurasi dalam function)

**Returns:** None

**Key Configurations:**
```python
batch_size = 32
learning_rate = 0.001
num_epochs = 20
```

#### `create_data_loaders(data_dir, batch_size=32)`
**Location**: `train_resnet.py`

Membuat data loaders untuk training dan validation.

**Parameters:**
- `data_dir` (Path): Directory dataset
- `batch_size` (int): Ukuran batch. Default: 32

**Returns:**
- `train_loader` (DataLoader): Train data loader
- `val_loader` (DataLoader): Validation data loader  
- `class_names` (list): List nama kelas

---

### Dataset Processing

#### `merge_and_split_datasets(train_ratio=0.7, val_ratio=0.2, test_ratio=0.1)`
**Location**: `scripts/merge_and_split.py`

Menggabungkan dataset Kaggle dan TrashNet kemudian membagi menjadi train/val/test.

**Parameters:**
- `train_ratio` (float): Rasio data training. Default: 0.7
- `val_ratio` (float): Rasio data validation. Default: 0.2
- `test_ratio` (float): Rasio data testing. Default: 0.1

**Returns:**
- `split_info` (dict): Informasi pembagian dataset

---

## 🌐 Streamlit App Components

### Main App Functions

#### `main()`
**Location**: `app.py`

Function utama untuk menjalankan aplikasi Streamlit.

#### `classify_single_image()`
**Location**: `app.py`

Interface untuk klasifikasi gambar tunggal.

#### `display_training_charts()`
**Location**: `app.py`

Menampilkan grafik hasil training.

#### `display_waste_guide()`
**Location**: `app.py`

Menampilkan panduan pembuangan sampah.

---

## 🔧 Configuration Classes

### Color Mapping

```python
color_map = {
    'cardboard': (139, 69, 19),      # Brown
    'glass': (0, 255, 255),          # Cyan
    'metal': (192, 192, 192),        # Silver
    'paper': (255, 255, 255),        # White
    'plastic': (255, 0, 0),          # Red
    'organic': (0, 255, 0),          # Green
    'textile': (255, 0, 255),        # Magenta
    'hazardous': (0, 0, 255),        # Blue
    'general_waste': (128, 128, 128) # Gray
}
```

### Waste Classes

```python
waste_classes = [
    'cardboard', 'general_waste', 'glass', 'hazardous', 
    'metal', 'organic', 'paper', 'plastic', 'textile'
]
```

---

## 📊 Data Structures

### Detection Result

```python
detection = {
    'box': [x1, y1, x2, y2],           # Bounding box coordinates
    'yolo_class': str,                  # YOLO detected class
    'yolo_confidence': float,           # YOLO confidence (0-1)
    'waste_class': str,                 # ResNet classified class
    'waste_confidence': float,          # ResNet confidence (0-1)
    'timestamp': float                  # Unix timestamp
}
```

### Training Results

```python
training_results = {
    'training_time_minutes': float,
    'best_val_accuracy': float,
    'test_accuracy': float,
    'num_epochs': int,
    'batch_size': int,
    'learning_rate': float,
    'class_names': list,
    'training_history': {
        'train_losses': list,
        'val_losses': list,
        'train_accs': list,
        'val_accs': list
    }
}
```

### Session Statistics

```python
session_data = {
    'timestamp': str,
    'mode': str,
    'processing_interval': float,
    'confidence_threshold': float,
    'total_detections': int,
    'detection_stats': dict,
    'session_duration': float,
    'average_fps': float,
    'detection_zone': tuple
}
```

---

## 🛠️ Error Handling

### Common Exceptions

#### `ModelLoadError`
Terjadi ketika model gagal dimuat.

**Causes:**
- File model tidak ditemukan
- Format model tidak valid
- CUDA out of memory

**Solutions:**
```python
try:
    classifier = WasteClassifier(model_path)
except Exception as e:
    print(f"Model load error: {e}")
    # Fallback to CPU or different model
```

#### `CameraError`
Terjadi ketika kamera tidak dapat diakses.

**Causes:**
- Kamera tidak terhubung
- Permission denied
- Kamera digunakan aplikasi lain

**Solutions:**
```python
cap = cv2.VideoCapture(camera_id)
if not cap.isOpened():
    print(f"Cannot open camera {camera_id}")
    # Try different camera ID or show error message
```

#### `CUDAError`
Terjadi ketika ada masalah dengan CUDA.

**Causes:**
- CUDA driver tidak kompatibel
- GPU memory insufficient
- CUDA not installed

**Solutions:**
```python
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {device}")
```

---

## 📝 Usage Examples

### Basic Classification

```python
from realtime_detect_classify import WasteClassifier
import cv2

# Initialize classifier
classifier = WasteClassifier('models/resnet_waste_classifier_best.pth')

# Load and classify image
image = cv2.imread('waste_image.jpg')
waste_class, confidence = classifier.classify_crop(image)

print(f"Classification: {waste_class}")
print(f"Confidence: {confidence:.3f}")
```

### Real-time Detection

```python
from improved_detection import ImprovedWasteDetector

# Initialize detector
detector = ImprovedWasteDetector(
    processing_interval=1.0,
    confidence_threshold=0.25
)

# Start real-time detection
detector.run_camera(camera_id=0)
```

### Batch Processing

```python
import os
from pathlib import Path

def batch_classify(input_dir, output_dir):
    classifier = WasteClassifier('models/resnet_waste_classifier_best.pth')
    
    results = []
    for img_file in Path(input_dir).glob("*.jpg"):
        image = cv2.imread(str(img_file))
        waste_class, confidence = classifier.classify_crop(image)
        
        results.append({
            'filename': img_file.name,
            'class': waste_class,
            'confidence': confidence
        })
    
    return results
```

---

## 🔄 API Workflow

### Training Workflow

```mermaid
graph TD
    A[Raw Dataset] --> B[merge_and_split.py]
    B --> C[Processed Dataset]
    C --> D[train_resnet.py]
    D --> E[Trained Model]
    E --> F[Model Evaluation]
```

### Detection Workflow

```mermaid
graph TD
    A[Camera Input] --> B[YOLO Detection]
    B --> C[Object Filtering]
    C --> D[ResNet Classification]
    D --> E[Result Display]
    E --> F[Statistics Update]
```

---

## 📊 Performance Metrics

### Model Performance

```python
def evaluate_model(model, test_loader, device):
    """
    Evaluate model performance on test set
    
    Returns:
        accuracy (float): Test accuracy
        report (str): Classification report
        confusion_matrix (numpy.ndarray): Confusion matrix
    """
    # Implementation details...
    pass
```

### Real-time Performance

```python
def monitor_performance():
    """
    Monitor real-time performance metrics
    
    Returns:
        fps (float): Frames per second
        latency (float): Processing latency in ms
        memory_usage (dict): GPU/CPU memory usage
    """
    # Implementation details...
    pass
```

---

## 🔧 Advanced Configuration

### Custom Model Training

```python
# Custom training parameters
CUSTOM_CONFIG = {
    'model_name': 'resnet50',
    'num_classes': 9,
    'learning_rate': 0.001,
    'batch_size': 32,
    'num_epochs': 20,
    'weight_decay': 1e-4,
    'step_size': 7,
    'gamma': 0.1
}
```

### Detection Parameters

```python
# Detection configuration
DETECTION_CONFIG = {
    'yolo_confidence': 0.25,
    'resnet_confidence': 0.3,
    'processing_interval': 1.0,
    'detection_zone_ratio': 0.8,
    'max_detections': 10
}
```

---

## 📚 Additional Resources

### Model Files
- `resnet_waste_classifier_best.pth` - Trained ResNet50 model
- `yolov8n.pt` - YOLOv8 nano model (auto-downloaded)

### Configuration Files
- `requirements.txt` - Python dependencies
- `.gitignore` - Git ignore rules
- `split_info.json` - Dataset split information

### Output Files
- `training_results.json` - Training metrics
- `session_stats/*.json` - Detection session logs
- `training_history.png` - Training curves
- `confusion_matrix.png` - Model confusion matrix

---

*API Reference last updated: October 6, 2025*

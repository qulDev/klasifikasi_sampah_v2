import torch
import cv2
import numpy as np
from pathlib import Path
import json
import time
from PIL import Image
import matplotlib.pyplot as plt

def test_yolo_detection():
    """Test YOLO detection functionality"""
    print("🔍 Testing YOLO Detection...")

    try:
        from ultralytics import YOLO

        # Load YOLOv8 model
        model = YOLO("yolov8n.pt")
        print("✅ YOLOv8 model loaded successfully")

        # Test with a simple image (create a test pattern)
        test_image = np.random.randint(0, 255, (640, 640, 3), dtype=np.uint8)

        # Run detection
        results = model(test_image, verbose=False)
        print(f"✅ YOLO detection completed. Found {len(results[0].boxes) if results[0].boxes else 0} objects")

        return True

    except Exception as e:
        print(f"❌ YOLO test failed: {e}")
        return False

def test_resnet_classification():
    """Test ResNet classification if model exists"""
    print("\n🧠 Testing ResNet Classification...")

    project_root = Path("/home/rizqullah/Development/PYTHON/klasifikasi_sampah_v2")
    model_path = project_root / "models/resnet_waste_classifier_best.pth"

    if not model_path.exists():
        print("⚠️  ResNet model not found. Train the model first.")
        return False

    try:
        from realtime_detect_classify import WasteClassifier

        # Load classifier
        classifier = WasteClassifier(str(model_path))
        print("✅ ResNet classifier loaded successfully")

        # Test with random image
        test_image = np.random.randint(0, 255, (224, 224, 3), dtype=np.uint8)

        # Classify
        waste_class, confidence = classifier.classify_crop(test_image)
        print(f"✅ Classification completed: {waste_class} (confidence: {confidence:.3f})")

        return True

    except Exception as e:
        print(f"❌ ResNet test failed: {e}")
        return False

def test_integrated_system():
    """Test the integrated detection and classification system"""
    print("\n🎯 Testing Integrated System...")

    project_root = Path("/home/rizqullah/Development/PYTHON/klasifikasi_sampah_v2")
    model_path = project_root / "models/resnet_waste_classifier_best.pth"

    try:
        from realtime_detect_classify import RealTimeWasteDetector

        # Initialize detector
        detector = RealTimeWasteDetector(
            yolo_model_path="yolov8n.pt",
            resnet_model_path=str(model_path) if model_path.exists() else None
        )

        print("✅ Integrated system initialized successfully")

        # Test with synthetic image
        test_frame = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)

        # Process frame
        processed_frame = detector.process_frame(test_frame)
        print("✅ Frame processing completed")

        return True

    except Exception as e:
        print(f"❌ Integrated system test failed: {e}")
        return False

def test_dataset_structure():
    """Test dataset structure and availability"""
    print("\n📁 Testing Dataset Structure...")

    project_root = Path("/home/rizqullah/Development/PYTHON/klasifikasi_sampah_v2")

    # Check raw datasets
    kaggle_path = project_root / "dataset/raw/kaggle/garbage_classification"
    trashnet_path = project_root / "dataset/raw/trashnet/dataset-resized"

    kaggle_exists = kaggle_path.exists()
    trashnet_exists = trashnet_path.exists()

    print(f"Kaggle dataset: {'✅' if kaggle_exists else '❌'} {kaggle_path}")
    print(f"TrashNet dataset: {'✅' if trashnet_exists else '❌'} {trashnet_path}")

    # Check processed datasets
    split_path = project_root / "data/split"
    train_exists = (split_path / "train").exists()
    val_exists = (split_path / "val").exists()
    test_exists = (split_path / "test").exists()

    print(f"Train split: {'✅' if train_exists else '❌'} {split_path / 'train'}")
    print(f"Validation split: {'✅' if val_exists else '❌'} {split_path / 'val'}")
    print(f"Test split: {'✅' if test_exists else '❌'} {split_path / 'test'}")

    # Count images if processed
    if train_exists:
        train_count = sum(len(list(class_dir.glob("*.jpg")))
                         for class_dir in (split_path / "train").iterdir()
                         if class_dir.is_dir())
        print(f"Training images: {train_count}")

    return kaggle_exists and trashnet_exists and train_exists

def test_dependencies():
    """Test all required dependencies"""
    print("\n📦 Testing Dependencies...")

    dependencies = {
        'torch': 'PyTorch',
        'torchvision': 'TorchVision',
        'cv2': 'OpenCV',
        'numpy': 'NumPy',
        'PIL': 'Pillow',
        'matplotlib': 'Matplotlib',
        'sklearn': 'Scikit-learn',
        'tqdm': 'TQDM',
        'streamlit': 'Streamlit',
        'ultralytics': 'Ultralytics (YOLOv8)'
    }

    failed_imports = []

    for module, name in dependencies.items():
        try:
            __import__(module)
            print(f"✅ {name}")
        except ImportError:
            print(f"❌ {name}")
            failed_imports.append(name)

    if failed_imports:
        print(f"\n⚠️  Failed imports: {', '.join(failed_imports)}")
        print("Run: pip install -r requirements.txt")
        return False

    return True

def generate_system_report():
    """Generate a comprehensive system report"""
    print("\n📊 Generating System Report...")

    project_root = Path("/home/rizqullah/Development/PYTHON/klasifikasi_sampah_v2")

    # System information
    report = {
        'timestamp': time.strftime('%Y-%m-%d %H:%M:%S'),
        'cuda_available': torch.cuda.is_available(),
        'gpu_name': torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        'pytorch_version': torch.__version__,
        'tests': {}
    }

    # Run tests
    report['tests']['dependencies'] = test_dependencies()
    report['tests']['dataset_structure'] = test_dataset_structure()
    report['tests']['yolo_detection'] = test_yolo_detection()
    report['tests']['resnet_classification'] = test_resnet_classification()
    report['tests']['integrated_system'] = test_integrated_system()

    # Check file existence
    important_files = {
        'train_resnet.py': 'Training script',
        'realtime_detect_classify.py': 'Real-time detection',
        'app.py': 'Streamlit app',
        'requirements.txt': 'Dependencies',
        'README.md': 'Documentation'
    }

    report['files'] = {}
    for file_path, description in important_files.items():
        file_exists = (project_root / file_path).exists()
        report['files'][file_path] = {
            'exists': file_exists,
            'description': description
        }
        print(f"{'✅' if file_exists else '❌'} {file_path} ({description})")

    # Save report
    report_path = project_root / "outputs/system_report.json"
    report_path.parent.mkdir(exist_ok=True)

    with open(report_path, 'w') as f:
        json.dump(report, f, indent=2)

    print(f"\n📄 System report saved: {report_path}")

    # Summary
    all_tests_passed = all(report['tests'].values())
    all_files_exist = all(info['exists'] for info in report['files'].values())

    print(f"\n🎯 System Status Summary:")
    print(f"  Tests passed: {'✅' if all_tests_passed else '❌'}")
    print(f"  Files complete: {'✅' if all_files_exist else '❌'}")
    print(f"  CUDA available: {'✅' if report['cuda_available'] else '❌'}")

    if report['gpu_name']:
        print(f"  GPU: {report['gpu_name']}")

    return report

def main():
    """Main testing function"""
    print("🧪 Smart Waste Classification System - System Test")
    print("=" * 60)

    # Generate comprehensive report
    report = generate_system_report()

    # Recommendations
    print(f"\n💡 Recommendations:")

    if not report['tests']['resnet_classification']:
        print("  📝 Train ResNet model: python train_resnet.py")

    if not report['tests']['dataset_structure']:
        print("  📝 Process dataset: python scripts/merge_and_split.py")

    if not report['cuda_available']:
        print("  ⚠️  CUDA not available - performance will be limited")

    print(f"\n🚀 Ready to run:")
    if report['tests']['integrated_system']:
        print("  🎥 Real-time detection: python realtime_detect_classify.py")

    if report['files']['app.py']['exists']:
        print("  🌐 Web interface: streamlit run app.py")

    print("\n✨ System test completed!")

if __name__ == "__main__":
    main()

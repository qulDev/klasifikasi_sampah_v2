import torch
import cv2
import numpy as np
from ultralytics import YOLO
from pathlib import Path
import torchvision.transforms as transforms
from PIL import Image
import json
import time

class YOLODetector:
    def __init__(self, model_path="yolov8n.pt", conf_threshold=0.25):
        """Initialize YOLO detector"""
        self.model = YOLO(model_path)
        self.conf_threshold = conf_threshold

        # Download model if not exists
        if not Path(model_path).exists() and model_path == "yolov8n.pt":
            print("📥 Downloading YOLOv8 model...")
            self.model = YOLO("yolov8n.pt")

        print(f"✅ YOLO model loaded: {model_path}")

    def detect_objects(self, frame):
        """Detect objects in frame"""
        results = self.model(frame, conf=self.conf_threshold, verbose=False)
        return results[0] if results else None

    def filter_relevant_objects(self, detections):
        """Filter detections to keep only objects that might be waste"""
        # COCO classes that might contain waste/recyclable items
        relevant_classes = {
            'bottle', 'cup', 'fork', 'knife', 'spoon', 'bowl',
            'banana', 'apple', 'sandwich', 'orange', 'broccoli', 'carrot',
            'cell phone', 'book', 'scissors', 'teddy bear', 'toothbrush',
            'laptop', 'mouse', 'remote', 'keyboard', 'backpack', 'handbag',
            'suitcase', 'umbrella', 'sports ball', 'kite', 'baseball bat',
            'skateboard', 'surfboard', 'tennis racket'
        }

        filtered_detections = []

        if detections.boxes is not None:
            for i, box in enumerate(detections.boxes):
                class_id = int(box.cls)
                class_name = self.model.names[class_id]
                confidence = float(box.conf)

                # Keep detection if it's a relevant class or has high confidence
                if class_name in relevant_classes or confidence > 0.7:
                    filtered_detections.append({
                        'box': box.xyxy[0].cpu().numpy(),  # [x1, y1, x2, y2]
                        'confidence': confidence,
                        'class_name': class_name,
                        'class_id': class_id
                    })

        return filtered_detections

class WasteClassifier:
    def __init__(self, model_path, device='cuda'):
        """Initialize waste classifier"""
        self.device = torch.device(device if torch.cuda.is_available() else 'cpu')
        self.model = None
        self.class_names = None
        self.transform = None

        self.load_model(model_path)
        self.setup_transforms()

        print(f"✅ Waste classifier loaded on {self.device}")

    def load_model(self, model_path):
        """Load trained ResNet model"""
        from train_resnet import WasteClassifier as ResNetModel

        # Load checkpoint
        checkpoint = torch.load(model_path, map_location=self.device)
        self.class_names = checkpoint['class_names']

        # Initialize model
        self.model = ResNetModel(num_classes=len(self.class_names))
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.model.to(self.device)
        self.model.eval()

    def setup_transforms(self):
        """Setup image transforms"""
        self.transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406],
                               std=[0.229, 0.224, 0.225])
        ])

    def classify_crop(self, crop):
        """Classify a cropped image"""
        if crop is None or crop.size == 0:
            return None, 0.0

        try:
            # Convert BGR to RGB
            if len(crop.shape) == 3:
                crop_rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
            else:
                crop_rgb = crop

            # Convert to PIL Image
            pil_image = Image.fromarray(crop_rgb)

            # Apply transforms
            input_tensor = self.transform(pil_image).unsqueeze(0).to(self.device)

            # Predict
            with torch.no_grad():
                outputs = self.model(input_tensor)
                probabilities = torch.nn.functional.softmax(outputs, dim=1)
                confidence, predicted = torch.max(probabilities, 1)

                predicted_class = self.class_names[predicted.item()]
                confidence_score = confidence.item()

                return predicted_class, confidence_score

        except Exception as e:
            print(f"Error in classification: {e}")
            return None, 0.0

class RealTimeWasteDetector:
    def __init__(self, yolo_model_path="yolov8n.pt", resnet_model_path=None):
        """Initialize real-time waste detection system"""
        self.yolo_detector = YOLODetector(yolo_model_path)

        # Initialize ResNet classifier if model exists
        self.waste_classifier = None
        if resnet_model_path and Path(resnet_model_path).exists():
            self.waste_classifier = WasteClassifier(resnet_model_path)

        # Color mapping for different waste types
        self.color_map = {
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

        # Statistics
        self.detection_count = {}
        self.fps_counter = 0
        self.fps_start_time = time.time()

    def get_color_for_class(self, class_name):
        """Get color for waste class"""
        return self.color_map.get(class_name, (255, 255, 255))

    def draw_detection(self, frame, detection, waste_class=None, waste_confidence=0.0):
        """Draw detection on frame"""
        x1, y1, x2, y2 = detection['box'].astype(int)
        confidence = detection['confidence']
        yolo_class = detection['class_name']

        # Choose color based on waste classification
        if waste_class:
            color = self.get_color_for_class(waste_class)
            label = f"{waste_class} ({waste_confidence:.2f})"
        else:
            color = (0, 255, 0)  # Green for YOLO detection only
            label = f"{yolo_class} ({confidence:.2f})"

        # Draw bounding box
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)

        # Draw label background
        label_size = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)[0]
        cv2.rectangle(frame, (x1, y1 - label_size[1] - 10),
                     (x1 + label_size[0], y1), color, -1)

        # Draw label text
        cv2.putText(frame, label, (x1, y1 - 5),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)

        # Update statistics
        if waste_class:
            if waste_class not in self.detection_count:
                self.detection_count[waste_class] = 0
            self.detection_count[waste_class] += 1

    def draw_statistics(self, frame):
        """Draw statistics on frame"""
        y_offset = 30

        # FPS
        cv2.putText(frame, f"FPS: {self.get_fps():.1f}", (10, y_offset),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        y_offset += 30

        # Detection counts
        if self.detection_count:
            cv2.putText(frame, "Detections:", (10, y_offset),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            y_offset += 25

            for waste_type, count in sorted(self.detection_count.items()):
                color = self.get_color_for_class(waste_type)
                cv2.putText(frame, f"{waste_type}: {count}", (20, y_offset),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
                y_offset += 20

    def get_fps(self):
        """Calculate FPS"""
        self.fps_counter += 1
        if self.fps_counter % 30 == 0:  # Update every 30 frames
            current_time = time.time()
            fps = 30 / (current_time - self.fps_start_time)
            self.fps_start_time = current_time
            return fps
        return 0

    def process_frame(self, frame):
        """Process a single frame"""
        # YOLO detection
        detections_result = self.yolo_detector.detect_objects(frame)

        if detections_result is None:
            return frame

        # Filter relevant objects
        filtered_detections = self.yolo_detector.filter_relevant_objects(detections_result)

        # Process each detection
        for detection in filtered_detections:
            waste_class = None
            waste_confidence = 0.0

            # Classify with ResNet if available
            if self.waste_classifier:
                x1, y1, x2, y2 = detection['box'].astype(int)

                # Extract crop with padding
                padding = 10
                x1_crop = max(0, x1 - padding)
                y1_crop = max(0, y1 - padding)
                x2_crop = min(frame.shape[1], x2 + padding)
                y2_crop = min(frame.shape[0], y2 + padding)

                crop = frame[y1_crop:y2_crop, x1_crop:x2_crop]

                if crop.size > 0:
                    waste_class, waste_confidence = self.waste_classifier.classify_crop(crop)

            # Draw detection
            self.draw_detection(frame, detection, waste_class, waste_confidence)

        # Draw statistics
        self.draw_statistics(frame)

        return frame

    def run_camera(self, camera_id=0):
        """Run real-time detection on camera"""
        print(f"🎥 Starting camera detection (Camera ID: {camera_id})")
        print("Press 'q' to quit, 'r' to reset statistics")

        cap = cv2.VideoCapture(camera_id)

        if not cap.isOpened():
            print(f"❌ Cannot open camera {camera_id}")
            return

        # Set camera properties
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
        cap.set(cv2.CAP_PROP_FPS, 30)

        while True:
            ret, frame = cap.read()
            if not ret:
                print("❌ Cannot read frame")
                break

            # Process frame
            processed_frame = self.process_frame(frame)

            # Display frame
            cv2.imshow('Waste Detection System', processed_frame)

            # Handle key presses
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
            elif key == ord('r'):
                self.detection_count.clear()
                print("📊 Statistics reset")

        # Cleanup
        cap.release()
        cv2.destroyAllWindows()

        # Print final statistics
        print("\n📊 Final Detection Statistics:")
        for waste_type, count in sorted(self.detection_count.items()):
            print(f"  {waste_type}: {count}")

def main():
    """Main function"""
    project_root = Path("/home/rizqullah/Development/PYTHON/klasifikasi_sampah_v2")
    resnet_model_path = project_root / "models/resnet_waste_classifier_best.pth"

    print("🚀 Initializing Real-Time Waste Detection System...")

    # Initialize detector
    detector = RealTimeWasteDetector(
        yolo_model_path="yolov8n.pt",
        resnet_model_path=resnet_model_path if resnet_model_path.exists() else None
    )

    # Check if ResNet model is available
    if detector.waste_classifier is None:
        print("⚠️  ResNet model not found. Running YOLO detection only.")
        print("   Train the ResNet model first using train_resnet.py")
    else:
        print("✅ Both YOLO and ResNet models loaded!")

    # Start detection
    try:
        detector.run_camera(camera_id=0)
    except KeyboardInterrupt:
        print("\n🛑 Detection stopped by user")
    except Exception as e:
        print(f"❌ Error: {e}")

if __name__ == "__main__":
    main()

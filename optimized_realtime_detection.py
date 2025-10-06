import cv2
import torch
import numpy as np
import time
from pathlib import Path
from ultralytics import YOLO
import threading
from queue import Queue
from collections import deque
import json

class OptimizedRealTimeDetector:
    def __init__(self, yolo_model_path="yolov8n.pt", resnet_model_path=None,
                 processing_interval=2.0, confidence_threshold=0.25):
        """
        Initialize optimized real-time waste detection system

        Args:
            yolo_model_path: Path to YOLO model
            resnet_model_path: Path to ResNet model
            processing_interval: Seconds between AI processing (untuk memberi jeda)
            confidence_threshold: Confidence threshold for YOLO detection
        """
        self.processing_interval = processing_interval
        self.confidence_threshold = confidence_threshold
        self.last_process_time = 0

        # Initialize YOLO
        print("🔍 Loading YOLO model...")
        self.yolo_model = YOLO(yolo_model_path)
        print("✅ YOLO model loaded")

        # Initialize ResNet classifier
        self.waste_classifier = None
        if resnet_model_path and Path(resnet_model_path).exists():
            print("🧠 Loading ResNet classifier...")
            try:
                from realtime_detect_classify import WasteClassifier
                self.waste_classifier = WasteClassifier(resnet_model_path)
                print("✅ ResNet classifier loaded")
            except Exception as e:
                print(f"⚠️ Failed to load ResNet: {e}")
        else:
            print("⚠️ ResNet model not found, using YOLO only")

        # Detection results storage
        self.current_detections = []
        self.detection_history = deque(maxlen=50)  # Keep last 50 detections
        self.frame_count = 0
        self.fps = 0
        self.fps_start_time = time.time()

        # Processing queue for background processing
        self.frame_queue = Queue(maxsize=2)
        self.result_queue = Queue(maxsize=2)
        self.processing_thread = None
        self.processing_active = False

        # Statistics
        self.detection_stats = {}
        self.total_detections = 0

        # Color mapping for waste types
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

    def start_processing_thread(self):
        """Start background processing thread"""
        self.processing_active = True
        self.processing_thread = threading.Thread(target=self._process_frames_background)
        self.processing_thread.daemon = True
        self.processing_thread.start()
        print("🔄 Background processing thread started")

    def stop_processing_thread(self):
        """Stop background processing thread"""
        self.processing_active = False
        if self.processing_thread and self.processing_thread.is_alive():
            self.processing_thread.join(timeout=2)
        print("🛑 Background processing thread stopped")

    def _process_frames_background(self):
        """Background thread for processing frames"""
        while self.processing_active:
            try:
                if not self.frame_queue.empty():
                    frame = self.frame_queue.get(timeout=1)

                    # Process with AI
                    detections = self._detect_and_classify(frame)

                    # Put results back
                    if not self.result_queue.full():
                        self.result_queue.put(detections)

                    # Sleep to control processing rate
                    time.sleep(self.processing_interval)
                else:
                    time.sleep(0.1)  # Short sleep if no frames

            except Exception as e:
                print(f"⚠️ Processing thread error: {e}")
                time.sleep(0.5)

    def _detect_and_classify(self, frame):
        """Detect and classify objects in frame"""
        detections = []

        try:
            # YOLO detection
            results = self.yolo_model(frame, conf=self.confidence_threshold, verbose=False)

            if results and results[0].boxes is not None:
                for box in results[0].boxes:
                    # Filter relevant objects
                    class_id = int(box.cls)
                    class_name = self.yolo_model.names[class_id]
                    confidence = float(box.conf)

                    # Only process high-confidence detections or relevant classes
                    relevant_classes = {
                        'bottle', 'cup', 'fork', 'knife', 'spoon', 'bowl',
                        'banana', 'apple', 'sandwich', 'orange', 'broccoli', 'carrot',
                        'cell phone', 'book', 'scissors', 'backpack', 'handbag',
                        'suitcase', 'umbrella', 'sports ball'
                    }

                    if class_name in relevant_classes or confidence > 0.7:
                        x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()

                        detection = {
                            'box': [int(x1), int(y1), int(x2), int(y2)],
                            'yolo_class': class_name,
                            'yolo_confidence': confidence,
                            'waste_class': None,
                            'waste_confidence': 0.0,
                            'timestamp': time.time()
                        }

                        # Classify with ResNet if available
                        if self.waste_classifier:
                            try:
                                # Extract crop with padding
                                padding = 10
                                h, w = frame.shape[:2]
                                x1_crop = max(0, int(x1) - padding)
                                y1_crop = max(0, int(y1) - padding)
                                x2_crop = min(w, int(x2) + padding)
                                y2_crop = min(h, int(y2) + padding)

                                crop = frame[y1_crop:y2_crop, x1_crop:x2_crop]

                                if crop.size > 0:
                                    waste_class, waste_conf = self.waste_classifier.classify_crop(crop)
                                    if waste_class and waste_conf > 0.3:  # Minimum confidence
                                        detection['waste_class'] = waste_class
                                        detection['waste_confidence'] = waste_conf
                            except Exception as e:
                                print(f"⚠️ Classification error: {e}")

                        detections.append(detection)

        except Exception as e:
            print(f"⚠️ Detection error: {e}")

        return detections

    def update_fps(self):
        """Update FPS calculation"""
        self.frame_count += 1
        if self.frame_count % 30 == 0:  # Update every 30 frames
            current_time = time.time()
            self.fps = 30 / (current_time - self.fps_start_time)
            self.fps_start_time = current_time

    def draw_detection(self, frame, detection):
        """Draw detection on frame"""
        x1, y1, x2, y2 = detection['box']

        # Choose display information
        if detection['waste_class']:
            class_name = detection['waste_class']
            confidence = detection['waste_confidence']
            color = self.color_map.get(class_name, (0, 255, 0))
            label = f"{class_name} ({confidence:.2f})"
        else:
            class_name = detection['yolo_class']
            confidence = detection['yolo_confidence']
            color = (0, 255, 0)
            label = f"{class_name} ({confidence:.2f})"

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
        if detection['waste_class']:
            waste_type = detection['waste_class']
            if waste_type not in self.detection_stats:
                self.detection_stats[waste_type] = 0
            self.detection_stats[waste_type] += 1
            self.total_detections += 1

    def draw_ui(self, frame):
        """Draw user interface elements"""
        h, w = frame.shape[:2]

        # Draw processing status
        current_time = time.time()
        time_since_last_process = current_time - self.last_process_time

        if time_since_last_process < self.processing_interval:
            status = f"Processing... ({self.processing_interval - time_since_last_process:.1f}s)"
            status_color = (0, 255, 255)  # Yellow
        else:
            status = "Ready to process"
            status_color = (0, 255, 0)  # Green

        # Status bar background
        cv2.rectangle(frame, (0, 0), (w, 150), (0, 0, 0), -1)
        cv2.rectangle(frame, (0, 0), (w, 150), (50, 50, 50), 2)

        # Draw status information
        y_offset = 25
        cv2.putText(frame, f"FPS: {self.fps:.1f}", (10, y_offset),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

        y_offset += 25
        cv2.putText(frame, status, (10, y_offset),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, status_color, 2)

        y_offset += 25
        cv2.putText(frame, f"Processing Interval: {self.processing_interval}s", (10, y_offset),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

        y_offset += 25
        cv2.putText(frame, f"Total Detections: {self.total_detections}", (10, y_offset),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

        # Draw detection statistics
        if self.detection_stats:
            y_offset += 25
            cv2.putText(frame, "Recent Detections:", (10, y_offset),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)

            x_stats = w - 300
            y_stats = 25
            for waste_type, count in sorted(self.detection_stats.items())[-5:]:  # Show last 5
                color = self.color_map.get(waste_type, (255, 255, 255))
                cv2.putText(frame, f"{waste_type}: {count}", (x_stats, y_stats),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
                y_stats += 20

        # Draw controls
        controls = [
            "Controls:",
            "Q - Quit",
            "R - Reset stats",
            "SPACE - Force process",
            "+/- - Adjust interval"
        ]

        y_controls = h - len(controls) * 20 - 10
        for control in controls:
            cv2.putText(frame, control, (10, y_controls),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.4, (200, 200, 200), 1)
            y_controls += 20

    def process_frame(self, frame):
        """Process a single frame with timing control"""
        current_time = time.time()

        # Check if it's time to process
        if current_time - self.last_process_time >= self.processing_interval:
            # Add frame to processing queue (non-blocking)
            if not self.frame_queue.full():
                self.frame_queue.put(frame.copy())
            self.last_process_time = current_time

        # Get latest results if available
        if not self.result_queue.empty():
            self.current_detections = self.result_queue.get()
            self.detection_history.append({
                'detections': self.current_detections.copy(),
                'timestamp': current_time
            })

        # Draw current detections
        for detection in self.current_detections:
            self.draw_detection(frame, detection)

        # Update FPS and draw UI
        self.update_fps()
        self.draw_ui(frame)

        return frame

    def run_camera(self, camera_id=0, window_name="Optimized Waste Detection"):
        """Run real-time detection with camera"""
        print(f"🎥 Starting optimized camera detection (Camera ID: {camera_id})")
        print(f"⏱️ Processing interval: {self.processing_interval} seconds")
        print("📋 Controls:")
        print("  Q - Quit")
        print("  R - Reset statistics")
        print("  SPACE - Force immediate processing")
        print("  + - Increase processing interval")
        print("  - - Decrease processing interval")

        cap = cv2.VideoCapture(camera_id)

        if not cap.isOpened():
            print(f"❌ Cannot open camera {camera_id}")
            return

        # Set camera properties
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
        cap.set(cv2.CAP_PROP_FPS, 30)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)  # Reduce buffer for lower latency

        # Start background processing
        self.start_processing_thread()

        try:
            while True:
                ret, frame = cap.read()
                if not ret:
                    print("❌ Cannot read frame")
                    break

                # Process frame
                processed_frame = self.process_frame(frame)

                # Display frame
                cv2.imshow(window_name, processed_frame)

                # Handle key presses
                key = cv2.waitKey(1) & 0xFF

                if key == ord('q') or key == 27:  # Q or ESC
                    break
                elif key == ord('r'):  # Reset statistics
                    self.detection_stats.clear()
                    self.total_detections = 0
                    self.current_detections.clear()
                    self.detection_history.clear()
                    print("📊 Statistics reset")
                elif key == ord(' '):  # Force processing
                    self.last_process_time = 0
                    print("🔄 Forced processing")
                elif key == ord('+') or key == ord('='):  # Increase interval
                    self.processing_interval = min(10.0, self.processing_interval + 0.5)
                    print(f"⏱️ Processing interval: {self.processing_interval}s")
                elif key == ord('-'):  # Decrease interval
                    self.processing_interval = max(0.5, self.processing_interval - 0.5)
                    print(f"⏱️ Processing interval: {self.processing_interval}s")

        except KeyboardInterrupt:
            print("\n🛑 Detection stopped by user")

        finally:
            # Cleanup
            self.stop_processing_thread()
            cap.release()
            cv2.destroyAllWindows()

            # Save final statistics
            if self.detection_stats:
                self.save_session_stats()

            print("\n📊 Final Detection Statistics:")
            print(f"  Total detections: {self.total_detections}")
            for waste_type, count in sorted(self.detection_stats.items()):
                print(f"  {waste_type}: {count}")

    def save_session_stats(self):
        """Save session statistics to file"""
        try:
            project_root = Path("/home/rizqullah/Development/PYTHON/klasifikasi_sampah_v2")
            stats_dir = project_root / "outputs/session_stats"
            stats_dir.mkdir(parents=True, exist_ok=True)

            timestamp = time.strftime("%Y%m%d_%H%M%S")
            stats_file = stats_dir / f"detection_session_{timestamp}.json"

            session_data = {
                'timestamp': timestamp,
                'processing_interval': self.processing_interval,
                'total_detections': self.total_detections,
                'detection_stats': self.detection_stats,
                'session_duration': time.time() - self.fps_start_time,
                'average_fps': self.fps
            }

            with open(stats_file, 'w') as f:
                json.dump(session_data, f, indent=2)

            print(f"📄 Session stats saved: {stats_file}")

        except Exception as e:
            print(f"⚠️ Failed to save stats: {e}")

def main():
    """Main function with configuration options"""
    project_root = Path("/home/rizqullah/Development/PYTHON/klasifikasi_sampah_v2")
    resnet_model_path = project_root / "models/resnet_waste_classifier_best.pth"

    print("🚀 Optimized Real-Time Waste Detection System")
    print("=" * 60)

    # Configuration
    processing_interval = 2.0  # Default 2 seconds between AI processing
    confidence_threshold = 0.25

    print(f"⚙️ Configuration:")
    print(f"  Processing interval: {processing_interval} seconds")
    print(f"  Confidence threshold: {confidence_threshold}")
    print(f"  ResNet model: {'✅ Available' if resnet_model_path.exists() else '❌ Not found'}")

    # Initialize detector
    detector = OptimizedRealTimeDetector(
        yolo_model_path="yolov8n.pt",
        resnet_model_path=str(resnet_model_path) if resnet_model_path.exists() else None,
        processing_interval=processing_interval,
        confidence_threshold=confidence_threshold
    )

    # Start detection
    try:
        detector.run_camera(camera_id=0)
    except Exception as e:
        print(f"❌ Error: {e}")

    print("✅ Detection system stopped")

if __name__ == "__main__":
    main()

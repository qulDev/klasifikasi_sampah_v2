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

class WasteFocusedDetector:
    def __init__(self, yolo_model_path="yolov8n.pt", resnet_model_path=None,
                 processing_interval=1.5, confidence_threshold=0.4):
        """
        Initialize waste-focused detection system

        Args:
            yolo_model_path: Path to YOLO model
            resnet_model_path: Path to ResNet model
            processing_interval: Seconds between AI processing
            confidence_threshold: Higher threshold for more selective detection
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
        self.detection_history = deque(maxlen=30)
        self.frame_count = 0
        self.fps = 0
        self.fps_start_time = time.time()

        # Processing queue for background processing
        self.frame_queue = Queue(maxsize=1)  # Smaller queue
        self.result_queue = Queue(maxsize=1)
        self.processing_thread = None
        self.processing_active = False

        # Statistics
        self.detection_stats = {}
        self.total_detections = 0

        # Define waste-specific object classes (LEBIH FOKUS PADA SAMPAH)
        self.waste_related_classes = {
            # Containers and bottles
            'bottle', 'cup', 'wine glass', 'bowl',

            # Utensils
            'fork', 'knife', 'spoon',

            # Food items (organic waste)
            'banana', 'apple', 'sandwich', 'orange', 'broccoli', 'carrot',
            'donut', 'cake', 'pizza', 'hot dog', 'hamburger',

            # Paper items
            'book', 'newspaper',

            # Electronic waste
            'cell phone', 'laptop', 'mouse', 'remote', 'keyboard',

            # Textile/clothing
            'backpack', 'handbag', 'suitcase', 'tie',

            # Tools and small items
            'scissors', 'toothbrush', 'hair dryer',

            # Sports items (often become waste)
            'sports ball', 'tennis racket', 'baseball bat',

            # Other common waste items
            'umbrella', 'clock', 'vase'
        }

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

        # Detection area (focus on center-bottom area where hands typically hold objects)
        self.detection_zone = None

    def set_detection_zone(self, frame_shape):
        """Set detection zone to focus on hand-held objects area"""
        h, w = frame_shape[:2]

        # Focus on center-bottom area (where people typically hold objects)
        zone_width = int(w * 0.6)  # 60% of frame width
        zone_height = int(h * 0.7)  # 70% of frame height

        x1 = (w - zone_width) // 2
        y1 = int(h * 0.2)  # Start from 20% down from top
        x2 = x1 + zone_width
        y2 = y1 + zone_height

        self.detection_zone = (x1, y1, x2, y2)
        return self.detection_zone

    def is_in_detection_zone(self, box):
        """Check if detected object is in the focus zone"""
        if self.detection_zone is None:
            return True

        x1, y1, x2, y2 = box
        zone_x1, zone_y1, zone_x2, zone_y2 = self.detection_zone

        # Check if center of object is in detection zone
        center_x = (x1 + x2) / 2
        center_y = (y1 + y2) / 2

        return (zone_x1 <= center_x <= zone_x2 and
                zone_y1 <= center_y <= zone_y2)

    def filter_objects_by_size(self, box, frame_shape):
        """Filter objects by reasonable hand-held size"""
        h, w = frame_shape[:2]
        x1, y1, x2, y2 = box

        obj_width = x2 - x1
        obj_height = y2 - y1
        obj_area = obj_width * obj_height
        frame_area = w * h

        # Object should be between 0.5% and 25% of frame area
        min_area = frame_area * 0.005
        max_area = frame_area * 0.25

        return min_area <= obj_area <= max_area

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
                    time.sleep(0.1)

            except Exception as e:
                print(f"⚠️ Processing thread error: {e}")
                time.sleep(0.5)

    def _detect_and_classify(self, frame):
        """Detect and classify waste objects in frame with stricter filtering"""
        detections = []

        try:
            # Set detection zone if not set
            if self.detection_zone is None:
                self.set_detection_zone(frame.shape)

            # YOLO detection
            results = self.yolo_model(frame, conf=self.confidence_threshold, verbose=False)

            if results and results[0].boxes is not None:
                for box in results[0].boxes:
                    class_id = int(box.cls)
                    class_name = self.yolo_model.names[class_id]
                    confidence = float(box.conf)

                    # FILTER 1: Only waste-related classes
                    if class_name not in self.waste_related_classes:
                        continue

                    x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                    box_coords = [x1, y1, x2, y2]

                    # FILTER 2: Must be in detection zone (hand-held area)
                    if not self.is_in_detection_zone(box_coords):
                        continue

                    # FILTER 3: Must be reasonable size for hand-held objects
                    if not self.filter_objects_by_size(box_coords, frame.shape):
                        continue

                    # FILTER 4: Higher confidence threshold for final selection
                    if confidence < 0.4:
                        continue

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
                            # Extract crop with minimal padding
                            padding = 5
                            h, w = frame.shape[:2]
                            x1_crop = max(0, int(x1) - padding)
                            y1_crop = max(0, int(y1) - padding)
                            x2_crop = min(w, int(x2) + padding)
                            y2_crop = min(h, int(y2) + padding)

                            crop = frame[y1_crop:y2_crop, x1_crop:x2_crop]

                            if crop.size > 0:
                                waste_class, waste_conf = self.waste_classifier.classify_crop(crop)
                                if waste_class and waste_conf > 0.5:  # Higher confidence for waste classification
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
        if self.frame_count % 30 == 0:
            current_time = time.time()
            self.fps = 30 / (current_time - self.fps_start_time)
            self.fps_start_time = current_time

    def draw_detection_zone(self, frame):
        """Draw the detection focus zone"""
        if self.detection_zone:
            x1, y1, x2, y2 = self.detection_zone

            # Draw detection zone border
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)

            # Add zone label
            cv2.putText(frame, "DETECTION ZONE", (x1 + 10, y1 + 25),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

            # Add instruction
            cv2.putText(frame, "Hold waste objects in this area", (x1 + 10, y2 - 10),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)

    def draw_detection(self, frame, detection):
        """Draw detection on frame"""
        x1, y1, x2, y2 = detection['box']

        # Choose display information
        if detection['waste_class']:
            class_name = detection['waste_class']
            confidence = detection['waste_confidence']
            color = self.color_map.get(class_name, (0, 255, 0))
            label = f"🗑️ {class_name} ({confidence:.2f})"
        else:
            class_name = detection['yolo_class']
            confidence = detection['yolo_confidence']
            color = (0, 255, 255)  # Yellow for YOLO-only detection
            label = f"📦 {class_name} ({confidence:.2f})"

        # Draw thick bounding box for better visibility
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 3)

        # Draw label background
        label_size = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)[0]
        cv2.rectangle(frame, (x1, y1 - label_size[1] - 15),
                     (x1 + label_size[0] + 10, y1), color, -1)

        # Draw label text
        cv2.putText(frame, label, (x1 + 5, y1 - 5),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 2)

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
            status = f"🔄 Processing... ({self.processing_interval - time_since_last_process:.1f}s)"
            status_color = (0, 255, 255)  # Yellow
        else:
            status = "✅ Ready - Hold waste object in green zone"
            status_color = (0, 255, 0)  # Green

        # Status bar background
        cv2.rectangle(frame, (0, 0), (w, 120), (0, 0, 0), -1)
        cv2.rectangle(frame, (0, 0), (w, 120), (50, 50, 50), 2)

        # Draw status information
        y_offset = 25
        cv2.putText(frame, f"🎯 Waste Focus Mode | FPS: {self.fps:.1f}", (10, y_offset),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

        y_offset += 25
        cv2.putText(frame, status, (10, y_offset),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, status_color, 2)

        y_offset += 25
        cv2.putText(frame, f"📊 Detections: {self.total_detections} | Interval: {self.processing_interval}s", (10, y_offset),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

        # Draw recent detection statistics in top-right
        if self.detection_stats:
            x_stats = w - 250
            y_stats = 25
            cv2.putText(frame, "Recent Waste:", (x_stats, y_stats),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 2)
            y_stats += 25

            for waste_type, count in sorted(self.detection_stats.items())[-4:]:  # Show last 4
                color = self.color_map.get(waste_type, (255, 255, 255))
                cv2.putText(frame, f"{waste_type}: {count}", (x_stats, y_stats),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
                y_stats += 20

        # Draw controls at bottom
        controls = [
            "🎮 Q=Quit | R=Reset | SPACE=Process | +/-=Interval",
            "💡 Hold waste objects in GREEN ZONE for detection"
        ]

        y_controls = h - len(controls) * 25 - 10
        for control in controls:
            cv2.putText(frame, control, (10, y_controls),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)
            y_controls += 25

    def process_frame(self, frame):
        """Process a single frame with timing control"""
        current_time = time.time()

        # Set detection zone if not set
        if self.detection_zone is None:
            self.set_detection_zone(frame.shape)

        # Check if it's time to process
        if current_time - self.last_process_time >= self.processing_interval:
            # Add frame to processing queue (non-blocking)
            if not self.frame_queue.full():
                self.frame_queue.put(frame.copy())
            self.last_process_time = current_time

        # Get latest results if available
        if not self.result_queue.empty():
            new_detections = self.result_queue.get()
            if new_detections:  # Only update if we have valid detections
                self.current_detections = new_detections
                self.detection_history.append({
                    'detections': self.current_detections.copy(),
                    'timestamp': current_time
                })

        # Draw detection zone first
        self.draw_detection_zone(frame)

        # Draw current detections
        for detection in self.current_detections:
            self.draw_detection(frame, detection)

        # Update FPS and draw UI
        self.update_fps()
        self.draw_ui(frame)

        return frame

    # ...existing code for run_camera, save_session_stats methods remain the same...

    def run_camera(self, camera_id=0, window_name="Waste-Focused Detection"):
        """Run real-time detection with camera focused on waste objects"""
        print(f"🎯 Starting waste-focused camera detection (Camera ID: {camera_id})")
        print(f"⏱️ Processing interval: {self.processing_interval} seconds")
        print("📋 Instructions:")
        print("  🗑️ Hold waste objects in the GREEN DETECTION ZONE")
        print("  📏 Keep objects 30-100cm from camera for best results")
        print("  💡 Ensure good lighting on the objects")
        print("\n🎮 Controls:")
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
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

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
                    self.processing_interval = min(5.0, self.processing_interval + 0.2)
                    print(f"⏱️ Processing interval: {self.processing_interval}s")
                elif key == ord('-'):  # Decrease interval
                    self.processing_interval = max(0.5, self.processing_interval - 0.2)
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
            print(f"  Total waste detections: {self.total_detections}")
            for waste_type, count in sorted(self.detection_stats.items()):
                print(f"  {waste_type}: {count}")

    def save_session_stats(self):
        """Save session statistics to file"""
        try:
            project_root = Path("/home/rizqullah/Development/PYTHON/klasifikasi_sampah_v2")
            stats_dir = project_root / "outputs/session_stats"
            stats_dir.mkdir(parents=True, exist_ok=True)

            timestamp = time.strftime("%Y%m%d_%H%M%S")
            stats_file = stats_dir / f"waste_focused_session_{timestamp}.json"

            session_data = {
                'timestamp': timestamp,
                'mode': 'waste_focused',
                'processing_interval': self.processing_interval,
                'confidence_threshold': self.confidence_threshold,
                'total_detections': self.total_detections,
                'detection_stats': self.detection_stats,
                'session_duration': time.time() - self.fps_start_time,
                'average_fps': self.fps,
                'detection_zone': self.detection_zone
            }

            with open(stats_file, 'w') as f:
                json.dump(session_data, f, indent=2)

            print(f"📄 Session stats saved: {stats_file}")

        except Exception as e:
            print(f"⚠️ Failed to save stats: {e}")

def main():
    """Main function for waste-focused detection"""
    project_root = Path("/home/rizqullah/Development/PYTHON/klasifikasi_sampah_v2")
    resnet_model_path = project_root / "models/resnet_waste_classifier_best.pth"

    print("🎯 Waste-Focused Real-Time Detection System")
    print("=" * 60)
    print("🔍 This system is optimized to detect ONLY waste objects")
    print("🚫 It will NOT scan faces or people - only waste items you hold")
    print("=" * 60)

    # Configuration optimized for waste detection
    processing_interval = 1.5  # Faster processing for hand-held objects
    confidence_threshold = 0.4  # Higher confidence to reduce false positives

    print(f"⚙️ Configuration:")
    print(f"  Processing interval: {processing_interval} seconds")
    print(f"  Confidence threshold: {confidence_threshold}")
    print(f"  Detection focus: Hand-held waste objects only")
    print(f"  ResNet model: {'✅ Available' if resnet_model_path.exists() else '❌ Not found'}")

    # Initialize detector
    detector = WasteFocusedDetector(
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

    print("✅ Waste-focused detection system stopped")

if __name__ == "__main__":
    main()

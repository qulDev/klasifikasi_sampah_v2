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

class ImprovedWasteDetector:
    def __init__(self, yolo_model_path="yolov8n.pt", resnet_model_path=None,
                 processing_interval=1.0, confidence_threshold=0.25):
        """
        Initialize improved waste detection system with more lenient settings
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
        self.detection_history = deque(maxlen=20)
        self.frame_count = 0
        self.fps = 0
        self.fps_start_time = time.time()

        # Processing queue
        self.frame_queue = Queue(maxsize=1)
        self.result_queue = Queue(maxsize=1)
        self.processing_thread = None
        self.processing_active = False

        # Statistics
        self.detection_stats = {}
        self.total_detections = 0

        # EXPANDED waste-related classes (lebih banyak objek yang bisa dideteksi)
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

            # Sports items
            'sports ball', 'tennis racket', 'baseball bat',

            # Other common items
            'umbrella', 'clock', 'vase', 'teddy bear',

            # Additional items for better detection
            'frisbee', 'kite', 'surfboard', 'skateboard'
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

        # Detection area (lebih besar dan fleksibel)
        self.detection_zone = None
        self.show_all_detections = False  # Mode untuk menampilkan semua deteksi

    def set_detection_zone(self, frame_shape):
        """Set larger, more flexible detection zone"""
        h, w = frame_shape[:2]

        # Zona deteksi yang lebih besar - 80% width, 80% height
        zone_width = int(w * 0.8)
        zone_height = int(h * 0.8)

        x1 = (w - zone_width) // 2
        y1 = int(h * 0.1)  # Start from 10% down from top
        x2 = x1 + zone_width
        y2 = y1 + zone_height

        self.detection_zone = (x1, y1, x2, y2)
        return self.detection_zone

    def is_in_detection_zone(self, box):
        """Check if detected object is in the focus zone (more lenient)"""
        if self.detection_zone is None or self.show_all_detections:
            return True

        x1, y1, x2, y2 = box
        zone_x1, zone_y1, zone_x2, zone_y2 = self.detection_zone

        # Check if ANY part of the object overlaps with detection zone
        return not (x2 < zone_x1 or x1 > zone_x2 or y2 < zone_y1 or y1 > zone_y2)

    def filter_objects_by_size(self, box, frame_shape):
        """More lenient size filtering"""
        h, w = frame_shape[:2]
        x1, y1, x2, y2 = box

        obj_width = x2 - x1
        obj_height = y2 - y1
        obj_area = obj_width * obj_height
        frame_area = w * h

        # Much more lenient size requirements - 0.1% to 50% of frame
        min_area = frame_area * 0.001  # Reduced from 0.005
        max_area = frame_area * 0.5    # Increased from 0.25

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
        """Detect and classify objects with more lenient filtering"""
        detections = []

        try:
            # Set detection zone if not set
            if self.detection_zone is None:
                self.set_detection_zone(frame.shape)

            # YOLO detection with lower confidence threshold
            results = self.yolo_model(frame, conf=self.confidence_threshold, verbose=False)

            if results and results[0].boxes is not None:
                print(f"🔍 YOLO found {len(results[0].boxes)} objects")  # Debug info

                for box in results[0].boxes:
                    class_id = int(box.cls)
                    class_name = self.yolo_model.names[class_id]
                    confidence = float(box.conf)

                    print(f"  - Found: {class_name} (conf: {confidence:.2f})")  # Debug info

                    # FILTER 1: Only waste-related classes (lebih permisif)
                    if class_name not in self.waste_related_classes:
                        print(f"    ❌ Not in waste classes")
                        continue

                    x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                    box_coords = [x1, y1, x2, y2]

                    # FILTER 2: Must be in detection zone (lebih permisif)
                    if not self.is_in_detection_zone(box_coords):
                        print(f"    ❌ Not in detection zone")
                        continue

                    # FILTER 3: Size filtering (lebih permisif)
                    if not self.filter_objects_by_size(box_coords, frame.shape):
                        print(f"    ❌ Size filter failed")
                        continue

                    # FILTER 4: Confidence threshold (diturunkan)
                    if confidence < 0.2:  # Lebih rendah dari 0.4
                        print(f"    ❌ Low confidence")
                        continue

                    print(f"    ✅ ACCEPTED: {class_name}")

                    detection = {
                        'box': [int(x1), int(y1), int(x2), int(y2)],
                        'yolo_class': class_name,
                        'yolo_confidence': confidence,
                        'waste_class': None,
                        'waste_confidence': 0.0,
                        'timestamp': time.time()
                    }

                    # Classify with ResNet if available (dengan confidence yang lebih rendah)
                    if self.waste_classifier:
                        try:
                            padding = 5
                            h, w = frame.shape[:2]
                            x1_crop = max(0, int(x1) - padding)
                            y1_crop = max(0, int(y1) - padding)
                            x2_crop = min(w, int(x2) + padding)
                            y2_crop = min(h, int(y2) + padding)

                            crop = frame[y1_crop:y2_crop, x1_crop:x2_crop]

                            if crop.size > 0:
                                waste_class, waste_conf = self.waste_classifier.classify_crop(crop)
                                if waste_class and waste_conf > 0.3:  # Diturunkan dari 0.5
                                    detection['waste_class'] = waste_class
                                    detection['waste_confidence'] = waste_conf
                                    print(f"    🗑️ Classified as: {waste_class} ({waste_conf:.2f})")
                        except Exception as e:
                            print(f"⚠️ Classification error: {e}")

                    detections.append(detection)
            else:
                print("🔍 No objects detected by YOLO")

        except Exception as e:
            print(f"⚠️ Detection error: {e}")

        print(f"📊 Final detections: {len(detections)}")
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
        if self.detection_zone and not self.show_all_detections:
            x1, y1, x2, y2 = self.detection_zone

            # Draw detection zone border
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)

            # Add zone label
            cv2.putText(frame, "DETECTION ZONE", (x1 + 10, y1 + 25),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

            # Add instruction
            cv2.putText(frame, "Hold objects in this area", (x1 + 10, y2 - 10),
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
        """Draw user interface elements with compact design"""
        h, w = frame.shape[:2]

        # Draw processing status
        current_time = time.time()
        time_since_last_process = current_time - self.last_process_time

        if time_since_last_process < self.processing_interval:
            status = f"🔄 Processing... ({self.processing_interval - time_since_last_process:.1f}s)"
            status_color = (0, 255, 255)
        else:
            status = "✅ Ready to detect objects"
            status_color = (0, 255, 0)

        # COMPACT Status bar background - reduced height from 140 to 80
        cv2.rectangle(frame, (0, 0), (w, 80), (0, 0, 0), -1)
        cv2.rectangle(frame, (0, 0), (w, 80), (50, 50, 50), 2)

        # Draw status information in one line
        y_offset = 20
        # Combine multiple info in one line
        main_info = f"🎯 Detection | FPS: {self.fps:.1f} | Total: {self.total_detections} | Conf: {self.confidence_threshold}"
        cv2.putText(frame, main_info, (10, y_offset),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

        y_offset += 20
        # Status and mode in one line
        mode_text = "All Frame" if self.show_all_detections else "Zone Only"
        status_line = f"{status} | Mode: {mode_text} | Interval: {self.processing_interval}s"
        cv2.putText(frame, status_line, (10, y_offset),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.4, status_color, 1)

        # Draw recent detection statistics in top-right corner - more compact
        if self.detection_stats:
            x_stats = w - 200  # Reduced width
            y_stats = 15
            cv2.putText(frame, "Recent:", (x_stats, y_stats),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.4, (200, 200, 200), 1)
            y_stats += 15

            # Show only top 3 recent detections
            for waste_type, count in sorted(self.detection_stats.items())[-3:]:
                color = self.color_map.get(waste_type, (255, 255, 255))
                cv2.putText(frame, f"{waste_type}: {count}", (x_stats, y_stats),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1)
                y_stats += 15

        # Draw controls at bottom - more compact
        controls = "🎮 Q=Quit | R=Reset | SPACE=Process | T=Toggle | +/-=Interval"

        y_controls = h - 25
        cv2.putText(frame, controls, (10, y_controls),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.4, (200, 200, 200), 1)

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

    def run_camera(self, camera_id=0, window_name="Improved Waste Detection"):
        """Run real-time detection with camera"""
        print(f"🎯 Starting improved waste detection (Camera ID: {camera_id})")
        print(f"⏱️ Processing interval: {self.processing_interval} seconds")
        print(f"🔍 Confidence threshold: {self.confidence_threshold}")
        print("📋 Instructions:")
        print("  🗑️ Hold objects in front of camera")
        print("  📏 Keep objects 30-100cm from camera")
        print("  💡 Ensure good lighting")
        print("\n🎮 Controls:")
        print("  Q - Quit")
        print("  R - Reset statistics")
        print("  SPACE - Force immediate processing")
        print("  T - Toggle detection mode (zone/all frame)")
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
                elif key == ord('t'):  # Toggle detection mode
                    self.show_all_detections = not self.show_all_detections
                    mode = "All Frame" if self.show_all_detections else "Zone Only"
                    print(f"🔄 Detection mode: {mode}")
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
            stats_file = stats_dir / f"improved_detection_session_{timestamp}.json"

            session_data = {
                'timestamp': timestamp,
                'mode': 'improved_detection',
                'processing_interval': self.processing_interval,
                'confidence_threshold': self.confidence_threshold,
                'total_detections': self.total_detections,
                'detection_stats': self.detection_stats,
                'session_duration': time.time() - self.fps_start_time,
                'average_fps': self.fps,
                'detection_zone': self.detection_zone,
                'show_all_detections': self.show_all_detections
            }

            with open(stats_file, 'w') as f:
                json.dump(session_data, f, indent=2)

            print(f"📄 Session stats saved: {stats_file}")

        except Exception as e:
            print(f"⚠️ Failed to save stats: {e}")

def main():
    """Main function for improved detection"""
    project_root = Path("/home/rizqullah/Development/PYTHON/klasifikasi_sampah_v2")
    resnet_model_path = project_root / "models/resnet_waste_classifier_best.pth"

    print("🔧 Improved Waste Detection System")
    print("=" * 60)
    print("🔍 More lenient detection settings for better object recognition")
    print("🎯 Try holding various objects in front of camera")
    print("=" * 60)

    # More lenient configuration
    processing_interval = 1.0   # Faster processing
    confidence_threshold = 0.25 # Lower confidence threshold

    print(f"⚙️ Configuration:")
    print(f"  Processing interval: {processing_interval} seconds")
    print(f"  Confidence threshold: {confidence_threshold} (more sensitive)")
    print(f"  Detection mode: Zone + All Frame toggle")
    print(f"  ResNet model: {'✅ Available' if resnet_model_path.exists() else '❌ Not found'}")

    # Initialize detector
    detector = ImprovedWasteDetector(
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

    print("✅ Improved detection system stopped")

if __name__ == "__main__":
    main()


"""
Late Entry Detection System - ESP32-CAM Edition
================================================
Connects to ESP32-CAM MJPEG stream, performs real-time face recognition,
detects late arrivals based on class schedule, and emails the HOD.

Flow:
  1. ESP32-CAM streams video over HTTP (MJPEG)
  2. Python captures frames from the stream
  3. Faces are detected & recognized using OpenCV LBPH
  4. If a known person enters during a class period → they are LATE
  5. Photo is captured and emailed to the HOD with:
     - Person name
     - Which hour they are late for
     - Timestamp of detection

Uses OpenCV LBPH Face Recognizer — lightweight, no TensorFlow/dlib needed.
"""

import cv2
import numpy as np
import os
import json
import sys
import logging
import requests
from datetime import datetime, time, date
import threading

# Import local modules
from face_trainer import load_trained_model, train_faces, detect_faces_robust
from email_notifier import send_late_entry_notification

# ─── Logging ─────────────────────────────────────────────────────
LOG_DIR = os.path.join(os.path.dirname(__file__), 'logs')
os.makedirs(LOG_DIR, exist_ok=True)

logger = logging.getLogger('late_entry_detector')
logger.setLevel(logging.DEBUG)

_fh = logging.FileHandler(os.path.join(LOG_DIR, 'detector.log'), encoding='utf-8')
_fh.setFormatter(logging.Formatter('%(asctime)s | %(levelname)-7s | %(message)s'))
logger.addHandler(_fh)

_ch = logging.StreamHandler()
_ch.setFormatter(logging.Formatter('[%(levelname)s] %(message)s'))
logger.addHandler(_ch)


# ─── ESP32 MJPEG Stream Reader ───────────────────────────────────

class ESP32StreamReader:
    """
    Reads MJPEG stream from ESP32-CAM over HTTP.

    Two strategies are tried in order:
      1. cv2.VideoCapture (OpenCV's built-in MJPEG reader — most reliable)
      2. Raw HTTP chunked reader (fallback if OpenCV can't open the URL)

    Supports auto-reconnect on stream drops.
    """

    def __init__(self, url, reconnect_attempts=5, timeout=30):
        self.url = url
        self.reconnect_attempts = reconnect_attempts
        self.timeout = timeout

        # Will hold either cv2.VideoCapture or be None (using HTTP fallback)
        self._cap = None
        self._use_opencv = False

        # HTTP fallback state
        self._stream = None
        self._iterator = None       # persistent iter_content generator
        self._buffer = b''
        self._connected = False

    def open(self):
        """Open the stream. Tries OpenCV first, then raw HTTP. Returns True on success."""
        for attempt in range(1, self.reconnect_attempts + 1):
            logger.info(f"Connecting to ESP32-CAM... (attempt {attempt}/{self.reconnect_attempts})")

            # ── Strategy 1: OpenCV VideoCapture (best for MJPEG) ──
            try:
                # Increase FFmpeg timeouts for slow ESP32 streams (microseconds)
                os.environ['OPENCV_FFMPEG_READ_TIMEOUT_MS'] = '60000'
                os.environ['OPENCV_FFMPEG_CAPTURE_OPTIONS'] = 'timeout;60000000|stimeout;60000000'

                cap = cv2.VideoCapture(self.url, cv2.CAP_FFMPEG)
                if cap.isOpened():
                    # Set buffer size to 1 frame to reduce latency
                    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
                    ret, frame = cap.read()
                    if ret and frame is not None:
                        self._cap = cap
                        self._use_opencv = True
                        self._connected = True
                        logger.info(f"ESP32-CAM connected via OpenCV: {self.url}")
                        return True
                    else:
                        cap.release()
                        logger.debug("OpenCV opened URL but failed to read first frame")
            except Exception as e:
                logger.debug(f"OpenCV attempt failed: {e}")

            # ── Strategy 2: Raw HTTP chunked reader ──
            try:
                self._stream = requests.get(
                    self.url,
                    stream=True,
                    timeout=self.timeout,
                    headers={
                        'User-Agent': 'LateEntryDetector/1.0',
                        'Accept': '*/*',
                        'Connection': 'keep-alive'
                    }
                )
                if self._stream.status_code == 200:
                    # Store a persistent iterator — this is critical!
                    # iter_content() returns a generator; we must keep the SAME one
                    # across multiple read() calls instead of recreating it.
                    self._iterator = self._stream.iter_content(chunk_size=4096)
                    self._buffer = b''
                    self._use_opencv = False
                    self._connected = True
                    logger.info(f"ESP32-CAM connected via HTTP stream: {self.url}")
                    return True
                else:
                    logger.warning(f"ESP32-CAM returned HTTP {self._stream.status_code}")
            except requests.RequestException as e:
                logger.warning(f"HTTP connection failed: {e}")

            if attempt < self.reconnect_attempts:
                import time as _t
                wait = min(2 * attempt, 10)
                logger.info(f"Retrying in {wait}s...")
                _t.sleep(wait)

        logger.error(f"Could not connect to ESP32-CAM after {self.reconnect_attempts} attempts")
        self._connected = False
        return False

    def read(self):
        """
        Read a single frame from the MJPEG stream.
        Returns (success: bool, frame: np.ndarray | None).
        """
        if not self._connected:
            return False, None

        # ── OpenCV path (simple, reliable) ──
        if self._use_opencv and self._cap is not None:
            ret, frame = self._cap.read()
            if ret and frame is not None:
                return True, frame
            else:
                logger.warning("OpenCV stream read returned empty frame")
                self._connected = False
                return False, None

        # ── HTTP chunked path ──
        if self._iterator is None:
            return False, None

        try:
            for chunk in self._iterator:
                self._buffer += chunk

                # MJPEG frames are bounded by SOI (0xFFD8) and EOI (0xFFD9)
                start = self._buffer.find(b'\xff\xd8')
                end = self._buffer.find(b'\xff\xd9')

                if start != -1 and end != -1 and end > start:
                    jpg_bytes = self._buffer[start:end + 2]
                    self._buffer = self._buffer[end + 2:]

                    frame = cv2.imdecode(
                        np.frombuffer(jpg_bytes, dtype=np.uint8),
                        cv2.IMREAD_COLOR
                    )
                    if frame is not None:
                        return True, frame

        except StopIteration:
            logger.warning("ESP32 HTTP stream ended")
            self._connected = False
        except Exception as e:
            logger.error(f"ESP32 stream read error: {e}")
            self._connected = False

        return False, None

    def release(self):
        """Close the stream (both OpenCV and HTTP)."""
        if self._cap is not None:
            self._cap.release()
            self._cap = None
        if self._stream:
            self._stream.close()
            self._stream = None
        self._iterator = None
        self._buffer = b''
        self._connected = False
        self._use_opencv = False

    def isOpened(self):
        return self._connected


# ─── Main Detector Class ─────────────────────────────────────────

class LateEntryDetector:
    def __init__(self):
        self.config = self._load_config()
        self.recognizer = None
        self.id_to_name = {}
        self.detected_today = {}   # Track who has been notified per period
        self._last_reset_date = date.today()
        self.captured_photos_dir = os.path.join(os.path.dirname(__file__), 'captured_photos')
        os.makedirs(self.captured_photos_dir, exist_ok=True)

        # Cache detection parameters
        self._update_detection_params()

        # Load trained face model
        self.load_faces()

    def _load_config(self):
        """Load configuration from config.json."""
        config_path = os.path.join(os.path.dirname(__file__), 'config.json')
        with open(config_path, 'r') as f:
            return json.load(f)

    def reload_config(self):
        """Reload configuration live."""
        self.config = self._load_config()
        self._update_detection_params()
        logger.info("Configuration reloaded")

    def _update_detection_params(self):
        """Cache frequently-used detection parameters."""
        det = self.config['detection']
        threshold = det.get('confidence_threshold', 0.75)
        self._dist_threshold = (1.0 - threshold) * 200
        if self._dist_threshold == 0:
            self._dist_threshold = 80
        self._frame_skip = det.get('frame_skip', 3)
        self._cooldown_seconds = det.get('cooldown_seconds', 60)

    def load_faces(self):
        """Load trained face recognition model."""
        data = load_trained_model()

        if data is None:
            logger.warning("No trained model found. Training now...")
            data = train_faces()
            if data is None:
                logger.error("Failed to train model! Please add face images to person folders.")
                sys.exit(1)
            data = load_trained_model()

        if data:
            self.recognizer = data['recognizer']
            self.id_to_name = data['id_to_name']
            logger.info(f"Loaded model with {len(self.id_to_name)} person(s): "
                        f"{', '.join(self.id_to_name.values())}")
        else:
            logger.error("Failed to load face recognition model!")
            sys.exit(1)

    def parse_time(self, time_str):
        """Parse time string (HH:MM) to time object."""
        try:
            h, m = map(int, time_str.split(':'))
            return time(h, m)
        except (ValueError, AttributeError):
            return None

    def get_current_class_period(self):
        """
        Determine which class period is currently active.
        Returns (period_name, is_active).
        If demo mode is enabled, uses the demo time window.
        """
        now = datetime.now().time()

        # Check demo mode first
        demo = self.config['demo_mode']
        if demo.get('enabled', False):
            demo_start = self.parse_time(demo.get('demo_start', ''))
            demo_end = self.parse_time(demo.get('demo_end', ''))
            if demo_start and demo_end and demo_start <= now <= demo_end:
                return ("Demo Period", True)

        # Check regular class schedule
        for period_info in self.config['class_schedule'].values():
            start_time = self.parse_time(period_info['start'])
            end_time = self.parse_time(period_info['end'])
            if start_time and end_time and start_time <= now <= end_time:
                return (period_info['name'], True)

        return (None, False)

    def recognize_face(self, gray_frame):
        """
        Detect and recognize faces in a grayscale frame.
        Returns list of (name, bbox, is_known, distance) tuples.
        """
        faces, processed_img = detect_faces_robust(gray_frame, is_training=False)

        results = []
        for (x, y, w, h) in faces:
            face_roi = processed_img[y:y + h, x:x + w]
            face_resized = cv2.resize(face_roi, (200, 200))
            face_equalized = cv2.equalizeHist(face_resized)

            if self.recognizer is not None:
                label, distance = self.recognizer.predict(face_equalized)
                if distance < self._dist_threshold:
                    name = self.id_to_name.get(label, "Unknown")
                    is_known = True

                    # Target person filter
                    target = self.config['detection'].get('target_person')
                    if target and name.lower() != target.lower():
                        name = "Unknown"
                        is_known = False
                else:
                    name = "Unknown"
                    is_known = False
            else:
                name = "Unknown"
                distance = 999
                is_known = False

            results.append((name, (y, x + w, y + h, x), is_known, distance))

        return results

    def capture_and_notify(self, frame, person_name, class_period):
        """
        Capture photo and send email notification to HOD in background thread.
        The email includes: person name, which hour they're late, timestamp, and photo.
        """
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"late_entry_{person_name}_{timestamp}.jpg"
        filepath = os.path.join(self.captured_photos_dir, filename)

        cv2.imwrite(filepath, frame)
        logger.info(f"Photo captured: {filepath}")

        # Send email in background thread so it doesn't block the stream
        def _send():
            success = send_late_entry_notification(
                person_name=person_name,
                photo_path=filepath,
                entry_time=datetime.now(),
                class_hour=class_period
            )
            if success:
                logger.info(f"Email sent to HOD for {person_name} (late in {class_period})")
            else:
                logger.error(f"Failed to send email for {person_name}")

        t = threading.Thread(target=_send, daemon=True)
        t.start()

    def should_notify(self, person_name, class_period):
        """Check if we should send notification (avoid duplicate alerts per period)."""
        today = date.today()
        if today != self._last_reset_date:
            self.detected_today.clear()
            self._last_reset_date = today
            logger.debug("Daily detection cache cleared")

        key = f"{person_name}_{class_period}_{today.isoformat()}"

        if key in self.detected_today:
            last_detection = self.detected_today[key]
            if (datetime.now() - last_detection).seconds < self._cooldown_seconds:
                return False

        self.detected_today[key] = datetime.now()
        return True

    def _connect_esp32(self):
        """Connect to ESP32-CAM stream."""
        camera_source = self.config['detection'].get('camera_source', '')

        if not isinstance(camera_source, str) or not camera_source.startswith('http'):
            logger.error("No valid ESP32-CAM URL found in config.json!")
            logger.error(f"  camera_source = {camera_source}")
            logger.error("  Expected format: http://<ESP32_IP>:81/stream")
            sys.exit(1)

        reconnect_attempts = self.config['detection'].get('stream_reconnect_attempts', 5)
        reader = ESP32StreamReader(camera_source, reconnect_attempts=reconnect_attempts)

        if not reader.open():
            logger.error("Could not connect to ESP32-CAM. Check that:")
            logger.error("  1. ESP32-CAM is powered on and connected to WiFi")
            logger.error("  2. The IP address in config.json is correct")
            logger.error(f"  3. Stream URL is reachable: {camera_source}")
            sys.exit(1)

        return reader

    def draw_ui(self, frame, faces, class_period, is_active):
        """Draw the detection UI overlay on the frame."""
        height, width = frame.shape[:2]

        # ── Header bar ──
        cv2.rectangle(frame, (0, 0), (width, 70), (40, 40, 40), -1)

        # Title
        cv2.putText(frame, "LATE ENTRY DETECTION SYSTEM", (10, 25),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

        # Current time
        current_time = datetime.now().strftime("%I:%M:%S %p")
        cv2.putText(frame, current_time, (width - 160, 25),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)

        # Source indicator
        cv2.putText(frame, "[ESP32-CAM]", (width - 160, 50),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 200, 255), 1)

        # Demo mode indicator
        if self.config['demo_mode'].get('enabled', False):
            cv2.putText(frame, "[DEMO]", (width - 80, 65),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 165, 255), 2)

        # ── Status bar ──
        if is_active and class_period:
            status_color = (0, 0, 255)
            status_text = f"DETECTING | {class_period}"
        else:
            status_color = (0, 255, 0)
            status_text = "IDLE | Outside class hours"

        cv2.putText(frame, status_text, (10, 55),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, status_color, 2)

        # Target person indicator
        target = self.config['detection'].get('target_person')
        if target:
            cv2.putText(frame, f"TARGET: {target.upper()}", (10, 85),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 200, 0), 2)

        # ── Face boxes ──
        for name, (top, right, bottom, left), is_known, dist in faces:
            if is_known:
                color = (0, 0, 255) if is_active else (0, 255, 0)
                label = f"{name} - LATE!" if is_active else name
            else:
                color = (0, 165, 255)
                label = "Unknown"

            label += f" ({dist:.0f})"

            cv2.rectangle(frame, (left, top), (right, bottom), color, 3)

            label_height = 30
            cv2.rectangle(frame, (left, bottom), (right, bottom + label_height), color, -1)
            cv2.putText(frame, label, (left + 5, bottom + 22),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

        # ── Footer ──
        footer_y = height - 35
        cv2.rectangle(frame, (0, footer_y - 5), (width, height), (40, 40, 40), -1)
        cv2.putText(frame, "Q: Quit | R: Reload Config | T: Re-train | D: Toggle Demo",
                    (10, footer_y + 18), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (200, 200, 200), 1)

        return frame

    def run(self):
        """
        Main detection loop.
        
        Flow:
          ESP32 stream → capture frame → detect faces → recognize person
          → check if class is active → if late → capture photo → email HOD
        """
        logger.info("=" * 60)
        logger.info("LATE ENTRY DETECTION SYSTEM — ESP32-CAM Edition")
        logger.info("=" * 60)

        # Connect to ESP32-CAM
        esp32 = self._connect_esp32()

        # Print schedule
        logger.info("Class Schedule:")
        for info in self.config['class_schedule'].values():
            logger.info(f"   - {info['name']}: {info['start']} - {info['end']}")

        if self.config['demo_mode'].get('enabled', False):
            logger.info(f"[DEMO MODE ACTIVE] "
                        f"{self.config['demo_mode']['demo_start']} - "
                        f"{self.config['demo_mode']['demo_end']}")

        logger.info("Detection active. Press 'Q' in the camera window to quit.")

        frame_count = 0
        last_faces = []
        class_period, is_active = None, False

        consecutive_failures = 0
        max_failures = 10  # give up after 10 consecutive reconnect failures

        try:
            while True:
                ret, frame = esp32.read()

                if not ret or frame is None:
                    consecutive_failures += 1
                    logger.warning(f"ESP32 stream lost (failure {consecutive_failures}/{max_failures}), reconnecting...")
                    esp32.release()

                    if consecutive_failures >= max_failures:
                        logger.error("Too many consecutive failures. Exiting.")
                        break

                    # Brief pause before reconnect to let ESP32 recover
                    import time as _t
                    _t.sleep(2)

                    if esp32.open():
                        consecutive_failures = 0  # reset on successful reconnect
                        continue
                    else:
                        # Don't exit — loop back and try again
                        continue

                consecutive_failures = 0  # reset on successful frame read
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

                # Process every Nth frame for performance
                if frame_count % self._frame_skip == 0:
                    last_faces = self.recognize_face(gray)
                    class_period, is_active = self.get_current_class_period()

                    # Check for late entries
                    if last_faces:
                        for name, location, is_known, conf in last_faces:
                            # Print verbose log for debugging and verification
                            logger.info(
                                f"Face detected: {name} | "
                                f"Distance: {conf:.1f} | "
                                f"Known: {is_known} | "
                                f"Class active: {is_active} ({class_period if class_period else 'None'})"
                            )
                            if is_active and is_known and self.should_notify(name, class_period):
                                logger.warning(
                                    f"LATE ENTRY DETECTED: {name} | "
                                    f"Hour: {class_period} | "
                                    f"Time: {datetime.now().strftime('%I:%M:%S %p')}"
                                )
                                self.capture_and_notify(frame.copy(), name, class_period)
                else:
                    class_period, is_active = self.get_current_class_period()

                # Draw UI and display
                display_frame = self.draw_ui(
                    frame.copy(), last_faces, class_period, is_active
                )
                cv2.imshow("Late Entry Detection System - ESP32-CAM", display_frame)

                # Handle key presses
                key = cv2.waitKey(1) & 0xFF

                if key == ord('q') or key == ord('Q'):
                    logger.info("Shutting down...")
                    break
                elif key == ord('r') or key == ord('R'):
                    self.reload_config()
                elif key == ord('t') or key == ord('T'):
                    logger.info("Re-training faces...")
                    train_faces()
                    self.load_faces()
                elif key == ord('d') or key == ord('D'):
                    self.config['demo_mode']['enabled'] = not self.config['demo_mode'].get('enabled', False)
                    status = "ENABLED" if self.config['demo_mode']['enabled'] else "DISABLED"
                    logger.info(f"Demo mode {status}")
                    # Persist toggle to config file
                    config_path = os.path.join(os.path.dirname(__file__), 'config.json')
                    with open(config_path, 'w') as f:
                        json.dump(self.config, f, indent=4)

                frame_count += 1

        finally:
            esp32.release()
            cv2.destroyAllWindows()
            logger.info("System shutdown complete")


# ─── Demo Mode Time Configuration ────────────────────────────────

def show_time_setup_dialog():
    """Interactive setup for demo mode times."""
    print("\n" + "=" * 60)
    print("DEMO MODE TIME CONFIGURATION")
    print("=" * 60)

    config_path = os.path.join(os.path.dirname(__file__), 'config.json')

    with open(config_path, 'r') as f:
        config = json.load(f)

    print(f"\nCurrent settings:")
    print(f"  Demo mode: {'ENABLED' if config['demo_mode']['enabled'] else 'DISABLED'}")
    print(f"  Demo start: {config['demo_mode']['demo_start']}")
    print(f"  Demo end: {config['demo_mode']['demo_end']}")

    print("\nOptions:")
    print("  1. Enable demo mode with custom time")
    print("  2. Disable demo mode (use regular schedule)")
    print("  3. Keep current settings")

    choice = input("\nEnter choice (1/2/3): ").strip()

    if choice == '1':
        print(f"\nCurrent time is: {datetime.now().strftime('%H:%M')}")
        start = input("Enter demo START time (HH:MM, 24hr format): ").strip()
        end = input("Enter demo END time (HH:MM, 24hr format): ").strip()

        config['demo_mode']['enabled'] = True
        config['demo_mode']['demo_start'] = start
        config['demo_mode']['demo_end'] = end

        with open(config_path, 'w') as f:
            json.dump(config, f, indent=4)

        print(f"\n[OK] Demo mode enabled: {start} - {end}")

    elif choice == '2':
        config['demo_mode']['enabled'] = False

        with open(config_path, 'w') as f:
            json.dump(config, f, indent=4)

        print("\n[OK] Demo mode disabled. Using regular class schedule.")

    else:
        print("\n[OK] Keeping current settings.")


# ─── Entry Point ─────────────────────────────────────────────────

if __name__ == "__main__":
    while True:
        print("\n" + "=" * 60)
        print("LATE ENTRY DETECTION & NOTIFICATION SYSTEM")
        print("ESP32-CAM Face Recognition for Classroom Management")
        print("=" * 60)

        # Show current ESP32 URL from config
        try:
            with open(os.path.join(os.path.dirname(__file__), 'config.json'), 'r') as f:
                _cfg = json.load(f)
            esp32_url = _cfg['detection'].get('camera_source', 'NOT SET')
            print(f"\n  ESP32-CAM Stream: {esp32_url}")
            demo_status = "ENABLED" if _cfg['demo_mode'].get('enabled') else "DISABLED"
            print(f"  Demo Mode: {demo_status}")
        except Exception:
            pass

        print("\nOptions:")
        print("  1. Start detection (ESP32-CAM stream)")
        print("  2. Configure demo mode times")
        print("  3. Train / Re-train faces")
        print("  4. Test email configuration")
        print("  5. Exit")

        choice = input("\nEnter choice (1-5): ").strip()

        if choice == '1':
            detector = LateEntryDetector()
            detector.run()
        elif choice == '2':
            show_time_setup_dialog()
        elif choice == '3':
            train_faces()
        elif choice == '4':
            from email_notifier import test_email_connection
            test_email_connection()
        elif choice == '5':
            print("\nExiting program...")
            break
        else:
            print("[!] Invalid choice. Please try again.")

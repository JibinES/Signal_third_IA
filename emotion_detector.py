"""
Emotion detection module using OpenCV and CNN
Configurable performance for different platforms
"""

import cv2
import numpy as np
from collections import deque
import threading
import time
import os

# Import performance configuration
try:
    from emotion_config import ACTIVE_PROFILE
except ImportError:
    # Fallback to default settings if config not available
    ACTIVE_PROFILE = {
        'camera_fps': 30,
        'camera_width': 640,
        'camera_height': 480,
        'frame_skip': 2,
        'face_detection_interval': 3,
        'emotion_history_size': 5,
        'detection_sleep': 0.03,
        'scale_factor': 1.1,
        'min_neighbors': 5,
        'min_face_size': (30, 30),
    }

class EmotionDetector:
    """Real-time emotion detection from webcam"""

    # Emotion categories (simplified from FER2013)
    EMOTIONS = ['angry', 'happy', 'sad']

    # FER2013 emotion labels (7 emotions) - order matches the model from emotions.py
    # Dictionary order: {0: "Angry", 1: "Disgusted", 2: "Fearful", 3: "Happy", 4: "Neutral", 5: "Sad", 6: "Surprised"}
    FER2013_EMOTIONS = ['angry', 'disgusted', 'fearful', 'happy', 'neutral', 'sad', 'surprised']

    # Mapping from FER2013 emotions to our 3 categories
    EMOTION_MAPPING = {
        'angry': 'angry',
        'disgusted': 'angry',
        'fearful': 'sad',
        'happy': 'happy',
        'neutral': 'neutral',
        'sad': 'sad',
        'surprised': 'happy'
    }

    def __init__(self, model_path='model.h5'):
        self.current_emotion = 'neutral'
        self.confidence = 0.0
        self.is_running = False
        self.capture = None
        self.detection_thread = None

        # Thread safety locks
        self.frame_lock = threading.Lock()
        self.emotion_lock = threading.Lock()
        self.latest_frame = None

        # Emotion history for smoothing (configurable buffer size)
        self.emotion_history = deque(maxlen=ACTIVE_PROFILE['emotion_history_size'])

        # Load Haar Cascade for face detection (lightweight, works on RPi)
        # First try local haarcascade file, then fallback to opencv default
        local_cascade_path = 'Emotion-detection/src/haarcascade_frontalface_default.xml'
        if os.path.exists(local_cascade_path):
            self.face_cascade = cv2.CascadeClassifier(local_cascade_path)
            print(f"Using local Haar Cascade from {local_cascade_path}")
        else:
            cascade_path = cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
            self.face_cascade = cv2.CascadeClassifier(cascade_path)
            print(f"Using OpenCV Haar Cascade")

        # Verify cascade loaded properly
        if self.face_cascade.empty():
            print("⚠️ Warning: Face cascade failed to load properly!")
            self.face_cascade = None

        # Try to load CNN emotion detection model
        self.emotion_model = None
        self.use_simple_detection = True  # Fallback to simple detection

        if os.path.exists(model_path):
            try:
                # Import tensorflow/keras only if model exists
                # For Raspberry Pi, we'll use TensorFlow Lite if available
                try:
                    # Try to use the mini Xception model architecture
                    from tensorflow.keras.models import Sequential
                    from tensorflow.keras.layers import Dense, Dropout, Flatten, Conv2D, MaxPooling2D

                    # Build the model architecture (matching the emotions.py structure)
                    model = Sequential()
                    model.add(Conv2D(32, kernel_size=(3, 3), activation='relu', input_shape=(48,48,1)))
                    model.add(Conv2D(64, kernel_size=(3, 3), activation='relu'))
                    model.add(MaxPooling2D(pool_size=(2, 2)))
                    model.add(Dropout(0.25))

                    model.add(Conv2D(128, kernel_size=(3, 3), activation='relu'))
                    model.add(MaxPooling2D(pool_size=(2, 2)))
                    model.add(Conv2D(128, kernel_size=(3, 3), activation='relu'))
                    model.add(MaxPooling2D(pool_size=(2, 2)))
                    model.add(Dropout(0.25))

                    model.add(Flatten())
                    model.add(Dense(1024, activation='relu'))
                    model.add(Dropout(0.5))
                    model.add(Dense(7, activation='softmax'))

                    # Load the weights
                    print(f"Loading mini Xception emotion detection model from {model_path}...")
                    model.load_weights(model_path)
                    self.emotion_model = model

                except Exception as e:
                    # Fallback to loading full model
                    from tensorflow import keras
                    print(f"Loading emotion detection model from {model_path}...")
                    self.emotion_model = keras.models.load_model(model_path)

                self.use_simple_detection = False
                print("✅ CNN model loaded successfully! Using ML-based emotion detection.")
                print("   Model: Mini Xception optimized for Raspberry Pi")

            except Exception as e:
                print(f"⚠️  Failed to load model: {e}")
                print("   Falling back to simple heuristic detection.")
        else:
            print(f"⚠️  Model file not found: {model_path}")
            print("   Using simple heuristic detection (not accurate).")

        print("Emotion detector initialized")

    def start(self, camera_source=1):
        """Start webcam capture and emotion detection
        
        Args:
            camera_source: Can be:
                - int: Camera device index (e.g., 0, 1)
                - str: IP camera URL (e.g., "http://192.168.1.45:8080/video")
        """
        try:
            is_ip_camera = isinstance(camera_source, str)
            
            if is_ip_camera:
                # IP Camera stream
                print(f"Connecting to IP camera: {camera_source}")
                self.capture = cv2.VideoCapture(camera_source)
                
                # Optimize buffer settings for IP camera
                self.capture.set(cv2.CAP_PROP_BUFFERSIZE, 1)  # Reduce latency
                
                if not self.capture.isOpened():
                    print(f"ERROR: Failed to connect to IP camera at {camera_source}")
                    print("Please check:")
                    print("  1. Camera URL is correct")
                    print("  2. Camera is accessible on the network")
                    print("  3. IP Webcam app is running on the phone")
                    return False
                
                # Test read a frame to ensure stream is working
                print("Testing camera stream...")
                ret, test_frame = self.capture.read()
                if not ret or test_frame is None or test_frame.size == 0:
                    print(f"ERROR: Connected to camera but cannot read frames")
                    print("Please check:")
                    print("  1. Camera stream is working (try in browser)")
                    print("  2. Network connection is stable")
                    self.capture.release()
                    return False
                
                print(f"✅ IP CAMERA CONNECTED: {camera_source}")
                print(f"   Resolution: {test_frame.shape[1]}x{test_frame.shape[0]}")
            else:
                # Local USB camera
                camera_index = camera_source
                
                # Check platform for camera backend
                import platform
                is_linux = platform.system() == 'Linux'
                
                if is_linux:
                    # THIS IS THE ONLY THING THAT WORKS ON BOOKWORM 64-BIT IN 2025
                    # Fixes for Zebronics webcam on Raspberry Pi
                    os.environ["OPENCV_VIDEOIO_PRIORITY_V4L2"] = "0"   # Force V4L2 first
                    os.environ["OPENCV_VIDEOIO_PRIORITY_MSMF"] = "0"   # KILL obsensor stub
                    os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = "video_codec;h264_cuvid"  # bonus speed

                    # FORCE USE /dev/video1 = MJPG NODE (INSTANT OPEN, 30 FPS)
                    self.capture = cv2.VideoCapture(camera_index, cv2.CAP_V4L2)
                    self.capture.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*'MJPG'))
                else:
                    # macOS or Windows - use default backend
                    print(f"Opening camera {camera_index} on {platform.system()}...")
                    self.capture = cv2.VideoCapture(camera_index)

                self.capture.set(cv2.CAP_PROP_FRAME_WIDTH, ACTIVE_PROFILE['camera_width'])
                self.capture.set(cv2.CAP_PROP_FRAME_HEIGHT, ACTIVE_PROFILE['camera_height'])
                self.capture.set(cv2.CAP_PROP_FPS, ACTIVE_PROFILE['camera_fps'])
                self.capture.set(cv2.CAP_PROP_BUFFERSIZE, 1)  # Reduce buffer size to prevent lag

                if not self.capture.isOpened():
                    if is_linux:
                        print(f"ERROR: Camera failed on /dev/video{camera_index}, trying /dev/video0...")
                        self.capture = cv2.VideoCapture(0, cv2.CAP_V4L2)  # fallback
                        self.capture.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*'MJPG'))
                    else:
                        print(f"ERROR: Camera {camera_index} failed, trying camera 0...")
                        self.capture = cv2.VideoCapture(0)
                    
                    self.capture.set(cv2.CAP_PROP_FRAME_WIDTH, ACTIVE_PROFILE['camera_width'])
                    self.capture.set(cv2.CAP_PROP_FRAME_HEIGHT, ACTIVE_PROFILE['camera_height'])
                    self.capture.set(cv2.CAP_PROP_FPS, ACTIVE_PROFILE['camera_fps'])
                    if not self.capture.isOpened():
                        print("Failed to open camera")
                        return False
                else:
                    if is_linux:
                        print(f"ZEBRONICS CAMERA OPENED SUCCESSFULLY ON /dev/video{camera_index} (MJPG)")
                    else:
                        print(f"✅ Camera {camera_index} opened successfully")

            # Reinitialize face cascade if needed
            if self.face_cascade is None or self.face_cascade.empty():
                print("Reinitializing face cascade...")
                local_cascade_path = 'Emotion-detection/src/haarcascade_frontalface_default.xml'
                if os.path.exists(local_cascade_path):
                    self.face_cascade = cv2.CascadeClassifier(local_cascade_path)
                else:
                    self.face_cascade = cv2.CascadeClassifier(
                        cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
                    )

            self.is_running = True
            self.latest_frame = None
            self.last_face_rect = None
            self.detection_thread = threading.Thread(target=self._detection_loop, daemon=True)
            self.detection_thread.start()

            print("Emotion detection started")
            return True

        except Exception as e:
            print(f"Error starting camera: {e}")
            return False

    def stop(self):
        """Stop emotion detection"""
        self.is_running = False
        if self.detection_thread:
            self.detection_thread.join(timeout=2)
        if self.capture:
            self.capture.release()
        print("Emotion detection stopped")

    def _detection_loop(self):
        """Main detection loop running in separate thread"""
        # Use configured performance settings
        frame_skip = ACTIVE_PROFILE['frame_skip']
        frame_count = 0

        # Cache for face detection results to reduce computation
        self.last_face_rect = None
        face_detection_interval = ACTIVE_PROFILE['face_detection_interval']
        consecutive_failures = 0
        max_consecutive_failures = 10

        while self.is_running:
            try:
                ret, frame = self.capture.read()

                if not ret or frame is None:
                    consecutive_failures += 1
                    if consecutive_failures >= max_consecutive_failures:
                        print(f"❌ Lost connection to camera after {max_consecutive_failures} failed reads")
                        self.is_running = False
                        break
                    time.sleep(0.1)
                    continue
                
                # Reset failure counter on successful read
                consecutive_failures = 0
                
                # Validate frame
                if frame.size == 0 or len(frame.shape) != 3:
                    print("⚠️ Invalid frame received, skipping...")
                    continue

                # Store latest frame for display (thread-safe)
                with self.frame_lock:
                    self.latest_frame = frame.copy()

                frame_count += 1

                # Skip frames for performance
                if frame_count % frame_skip != 0:
                    continue

                # Detect emotion in frame with optimized face detection
                emotion, confidence, face_rect = self._detect_emotion_optimized(frame,
                                                                               frame_count,
                                                                               face_detection_interval)

                # Update cached face rectangle
                if face_rect is not None:
                    self.last_face_rect = face_rect

                if emotion:
                    with self.emotion_lock:
                        self.emotion_history.append(emotion)
                        # Get most common emotion from recent history
                        if len(self.emotion_history) > 0:
                            self.current_emotion = max(set(self.emotion_history),
                                                      key=self.emotion_history.count)
                            self.confidence = confidence

                # Use configured sleep time
                time.sleep(ACTIVE_PROFILE['detection_sleep'])

            except Exception as e:
                print(f"⚠️ Error in detection loop: {e}")
                consecutive_failures += 1
                if consecutive_failures >= max_consecutive_failures:
                    print(f"❌ Too many errors, stopping detection")
                    self.is_running = False
                    break
                time.sleep(0.1)
                time.sleep(0.1)  # Prevent tight error loop

    def _detect_emotion_optimized(self, frame, frame_count, face_detection_interval):
        """
        Optimized emotion detection for Raspberry Pi
        Reuses face detection results across frames to reduce computation
        """
        try:
            # Convert to grayscale
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

            face_rect = self.last_face_rect

            # Only detect faces every N frames or if we don't have a face yet
            if (frame_count % face_detection_interval == 0 or face_rect is None) and self.face_cascade is not None:
                try:
                    faces = self.face_cascade.detectMultiScale(
                        gray,
                        scaleFactor=ACTIVE_PROFILE['scale_factor'],
                        minNeighbors=ACTIVE_PROFILE['min_neighbors'],
                        minSize=ACTIVE_PROFILE['min_face_size']
                    )

                    if len(faces) > 0:
                        # Get the largest face
                        face_rect = max(faces, key=lambda rect: rect[2] * rect[3])
                    else:
                        face_rect = None
                except cv2.error as e:
                    print(f"Face detection error: {e}")
                    face_rect = None

            # If we have a face (either new or cached), process it
            if face_rect is not None:
                x, y, w, h = face_rect

                # Validate face rectangle bounds
                if x < 0 or y < 0 or w <= 0 or h <= 0:
                    return None, 0.0, None

                # Add some padding to account for movement between frames
                padding = 10
                x_start = max(0, x - padding)
                y_start = max(0, y - padding)
                x_end = min(gray.shape[1], x + w + padding)
                y_end = min(gray.shape[0], y + h + padding)

                # Extract face ROI
                face_roi = gray[y_start:y_end, x_start:x_end]

                if face_roi.size > 0:
                    if self.use_simple_detection:
                        emotion, confidence = self._simple_emotion_heuristic(face_roi)
                    else:
                        emotion, confidence = self._ml_emotion_detection(face_roi)
                    return emotion, confidence, face_rect

        except Exception as e:
            print(f"Error in emotion detection: {e}")

        return None, 0.0, None

    def _detect_emotion(self, frame):
        """
        Detect emotion from a single frame
        Uses simple heuristics for demonstration (can be replaced with ML model)
        """
        # Convert to grayscale
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        # Detect faces
        faces = self.face_cascade.detectMultiScale(
            gray,
            scaleFactor=1.1,
            minNeighbors=5,
            minSize=(30, 30)
        )

        if len(faces) == 0:
            return None, 0.0

        # Get the largest face
        largest_face = max(faces, key=lambda rect: rect[2] * rect[3])
        x, y, w, h = largest_face

        # Extract face ROI
        face_roi = gray[y:y+h, x:x+w]

        if self.use_simple_detection:
            # Simple heuristic-based emotion detection (placeholder)
            # In production, replace with trained CNN model
            emotion, confidence = self._simple_emotion_heuristic(face_roi)
        else:
            # Use ML model (when available)
            emotion, confidence = self._ml_emotion_detection(face_roi)

        return emotion, confidence

    def _simple_emotion_heuristic(self, face_roi):
        """
        Simple heuristic-based emotion detection
        This is a placeholder - replace with trained model for better accuracy

        For demo purposes, this uses basic image features
        """
        if face_roi.size == 0:
            return 'neutral', 0.0

        # Resize for consistent processing
        face_roi = cv2.resize(face_roi, (48, 48))

        # Calculate basic features
        mean_intensity = np.mean(face_roi)
        std_intensity = np.std(face_roi)

        # Get upper and lower face regions
        upper_face = face_roi[:24, :]
        lower_face = face_roi[24:, :]

        upper_mean = np.mean(upper_face)
        lower_mean = np.mean(lower_face)

        # Simple heuristics (these are rough approximations)
        # Happy: mouth region brighter (smiling), eyebrows raised
        # Sad: mouth region darker, eyebrows lowered
        # Angry: overall darker, furrowed brows

        face_ratio = lower_mean / (upper_mean + 1)

        # Decision logic (simplified)
        if face_ratio > 1.1:
            emotion = 'happy'
            confidence = min(0.8, (face_ratio - 1.1) * 2)
        elif face_ratio < 0.9:
            if mean_intensity < 100:
                emotion = 'angry'
                confidence = min(0.8, (0.9 - face_ratio) * 2)
            else:
                emotion = 'sad'
                confidence = min(0.8, (0.9 - face_ratio) * 2)
        else:
            emotion = 'neutral'
            confidence = 0.5

        return emotion, confidence

    def _ml_emotion_detection(self, face_roi):
        """
        ML-based emotion detection using trained CNN model
        Uses pre-trained model on FER2013 dataset
        """
        if self.emotion_model is None:
            return self._simple_emotion_heuristic(face_roi)

        try:
            # Preprocess the face ROI for the model
            # FER2013 models expect 48x48 grayscale images
            face_resized = cv2.resize(face_roi, (48, 48))

            # Normalize pixel values to 0-1
            face_normalized = face_resized / 255.0

            # Reshape for model input: (1, 48, 48, 1)
            face_input = np.expand_dims(face_normalized, axis=0)
            face_input = np.expand_dims(face_input, axis=-1)

            # Run inference
            predictions = self.emotion_model.predict(face_input, verbose=0)[0]

            # Get the emotion with highest confidence
            emotion_idx = np.argmax(predictions)
            confidence = float(predictions[emotion_idx])

            # Get emotion label
            fer2013_emotion = self.FER2013_EMOTIONS[emotion_idx]

            # Map to our simplified categories
            simplified_emotion = self.EMOTION_MAPPING.get(fer2013_emotion, 'neutral')

            return simplified_emotion, confidence

        except Exception as e:
            print(f"Error in ML emotion detection: {e}")
            return self._simple_emotion_heuristic(face_roi)

    def get_current_emotion(self):
        """Get the current detected emotion"""
        with self.emotion_lock:
            return self.current_emotion, self.confidence

    def get_camera_frame(self):
        """Get the current camera frame for display"""
        try:
            # Use the latest stored frame instead of reading directly
            with self.frame_lock:
                if self.latest_frame is not None:
                    frame = self.latest_frame.copy()
                else:
                    # Fallback to direct read if no stored frame
                    if self.capture and self.capture.isOpened():
                        ret, frame = self.capture.read()
                        if not ret:
                            return None
                    else:
                        return None

            # Draw face detection box (with error handling)
            if self.face_cascade is not None and self.last_face_rect is not None:
                try:
                    x, y, w, h = self.last_face_rect

                    # Validate bounds
                    if (x >= 0 and y >= 0 and w > 0 and h > 0 and
                        x + w <= frame.shape[1] and y + h <= frame.shape[0]):

                        color = self._get_emotion_color(self.current_emotion)
                        cv2.rectangle(frame, (x, y), (x+w, y+h), color, 2)

                        # Draw emotion label
                        label = f"{self.current_emotion.capitalize()} ({self.confidence:.2f})"
                        cv2.putText(frame, label, (x, y-10),
                                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
                except Exception as e:
                    print(f"Error drawing face rectangle: {e}")

            return frame

        except Exception as e:
            print(f"Error getting camera frame: {e}")
            return None

    def _get_emotion_color(self, emotion):
        """Get color for emotion (BGR format for OpenCV)"""
        colors = {
            'happy': (0, 255, 0),    # Green
            'sad': (0, 165, 255),    # Orange
            'angry': (0, 0, 255),    # Red
            'neutral': (255, 255, 255)  # White
        }
        return colors.get(emotion, (255, 255, 255))

"""
Optimized emotion detection module for Raspberry Pi
Supports both TensorFlow Lite and regular TensorFlow models
"""

import cv2
import numpy as np
from collections import deque
import threading
import time
import os

class EmotionDetectorLite:
    """Optimized emotion detection for Raspberry Pi using TFLite when available"""

    # Emotion categories
    EMOTIONS = ['angry', 'happy', 'sad']

    # FER2013 emotion labels matching the model from emotions.py
    FER2013_EMOTIONS = ['angry', 'disgusted', 'fearful', 'happy', 'neutral', 'sad', 'surprised']

    # Mapping to simplified categories
    EMOTION_MAPPING = {
        'angry': 'angry',
        'disgusted': 'angry',
        'fearful': 'sad',
        'happy': 'happy',
        'neutral': 'neutral',
        'sad': 'sad',
        'surprised': 'happy'
    }

    def __init__(self, model_path='model.h5', use_tflite=True):
        self.current_emotion = 'neutral'
        self.confidence = 0.0
        self.is_running = False
        self.capture = None
        self.detection_thread = None
        self.use_tflite = use_tflite

        # Emotion history for smoothing
        self.emotion_history = deque(maxlen=8)  # Smaller buffer for RPi

        # Load Haar Cascade
        local_cascade = 'Emotion-detection/src/haarcascade_frontalface_default.xml'
        if os.path.exists(local_cascade):
            self.face_cascade = cv2.CascadeClassifier(local_cascade)
        else:
            self.face_cascade = cv2.CascadeClassifier(
                cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
            )

        # Initialize model
        self.model = None
        self.interpreter = None
        self.use_simple_detection = True

        # Try to load TFLite model first for better RPi performance
        if use_tflite and os.path.exists('model.tflite'):
            try:
                import tflite_runtime.interpreter as tflite
                print("Loading TFLite model for optimal Raspberry Pi performance...")
                self.interpreter = tflite.Interpreter(model_path='model.tflite')
                self.interpreter.allocate_tensors()

                # Get input and output details
                self.input_details = self.interpreter.get_input_details()
                self.output_details = self.interpreter.get_output_details()

                self.use_simple_detection = False
                print("✅ TFLite model loaded! Optimized for Raspberry Pi")

            except ImportError:
                print("TFLite runtime not found, trying regular TensorFlow...")
                self._load_keras_model(model_path)
            except Exception as e:
                print(f"Failed to load TFLite model: {e}")
                self._load_keras_model(model_path)
        else:
            self._load_keras_model(model_path)

    def _load_keras_model(self, model_path):
        """Load regular Keras/TensorFlow model"""
        if os.path.exists(model_path):
            try:
                from tensorflow.keras.models import Sequential
                from tensorflow.keras.layers import Dense, Dropout, Flatten, Conv2D, MaxPooling2D

                # Build model architecture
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

                print(f"Loading Keras model from {model_path}...")
                model.load_weights(model_path)
                self.model = model
                self.use_simple_detection = False
                print("✅ Keras model loaded successfully!")

            except Exception as e:
                print(f"Failed to load Keras model: {e}")
                print("Using simple detection fallback")

    def start(self, camera_source=1):
        """Start emotion detection
        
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

                # Optimize camera settings for RPi
                self.capture.set(cv2.CAP_PROP_FRAME_WIDTH, 320)  # Lower resolution
                self.capture.set(cv2.CAP_PROP_FRAME_HEIGHT, 240)
                self.capture.set(cv2.CAP_PROP_FPS, 10)  # Lower FPS
                self.capture.set(cv2.CAP_PROP_BUFFERSIZE, 1)  # Reduce buffer

                if not self.capture.isOpened():
                    if is_linux:
                        print(f"ERROR: Camera failed on /dev/video{camera_index}, trying /dev/video0...")
                        self.capture = cv2.VideoCapture(0, cv2.CAP_V4L2)  # fallback
                        self.capture.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*'MJPG'))
                    else:
                        print(f"ERROR: Camera {camera_index} failed, trying camera 0...")
                        self.capture = cv2.VideoCapture(0)
                    
                    self.capture.set(cv2.CAP_PROP_FRAME_WIDTH, 320)
                    self.capture.set(cv2.CAP_PROP_FRAME_HEIGHT, 240)
                    self.capture.set(cv2.CAP_PROP_FPS, 10)
                    if not self.capture.isOpened():
                        print("Failed to open camera")
                        return False
                else:
                    if is_linux:
                        print(f"ZEBRONICS CAMERA OPENED SUCCESSFULLY ON /dev/video{camera_index} (MJPG)")
                    else:
                        print(f"✅ Camera {camera_index} opened successfully")

            self.is_running = True
            self.detection_thread = threading.Thread(target=self._detection_loop, daemon=True)
            self.detection_thread.start()

            print("Emotion detection started (RPi optimized)")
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

    def _detection_loop(self):
        """Optimized detection loop for Raspberry Pi"""
        frame_skip = 5  # Process every 5th frame
        frame_count = 0
        self.last_face_rect = None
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

                frame_count += 1
                if frame_count % frame_skip != 0:
                    continue

                # Process frame
                emotion, confidence = self._detect_emotion(frame)

                if emotion:
                    self.emotion_history.append(emotion)
                    if len(self.emotion_history) >= 3:  # Need at least 3 samples
                        self.current_emotion = max(set(self.emotion_history),
                                                  key=self.emotion_history.count)
                        self.confidence = confidence

                time.sleep(0.1)  # 10 FPS max
                
            except Exception as e:
                print(f"⚠️ Error in detection loop: {e}")
                consecutive_failures += 1
                if consecutive_failures >= max_consecutive_failures:
                    print(f"❌ Too many errors, stopping detection")
                    self.is_running = False
                    break
                time.sleep(0.1)

    def _detect_emotion(self, frame):
        """Detect emotion from frame"""
        try:
            # Validate frame
            if frame is None or frame.size == 0:
                return None, 0.0
            
            # Convert and resize for faster processing
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            gray_small = cv2.resize(gray, (160, 120))  # Smaller for face detection

            # Detect faces on smaller image
            faces = self.face_cascade.detectMultiScale(
                gray_small,
                scaleFactor=1.3,
                minNeighbors=3,
                minSize=(20, 20)
            )

            if len(faces) == 0:
                return None, 0.0
        except Exception as e:
            print(f"⚠️ Error in face detection: {e}")
            return None, 0.0

        # Scale face coordinates back to original size
        scale_x = gray.shape[1] / gray_small.shape[1]
        scale_y = gray.shape[0] / gray_small.shape[0]

        x, y, w, h = faces[0]  # Take first face
        x = int(x * scale_x)
        y = int(y * scale_y)
        w = int(w * scale_x)
        h = int(h * scale_y)

        # Extract and process face
        face_roi = gray[y:y+h, x:x+w]

        if face_roi.size == 0:
            return None, 0.0

        # Resize to 48x48 for model
        face_resized = cv2.resize(face_roi, (48, 48))

        if self.use_simple_detection:
            return self._simple_detection(face_resized)
        elif self.interpreter:
            return self._tflite_inference(face_resized)
        elif self.model:
            return self._keras_inference(face_resized)

        return None, 0.0

    def _tflite_inference(self, face_image):
        """Run inference with TFLite model"""
        try:
            # Preprocess
            input_data = face_image.astype(np.float32) / 255.0
            input_data = np.expand_dims(input_data, axis=0)
            input_data = np.expand_dims(input_data, axis=-1)

            # Run inference
            self.interpreter.set_tensor(self.input_details[0]['index'], input_data)
            self.interpreter.invoke()

            # Get predictions
            predictions = self.interpreter.get_tensor(self.output_details[0]['index'])[0]
            emotion_idx = np.argmax(predictions)
            confidence = float(predictions[emotion_idx])

            # Map to emotion
            fer_emotion = self.FER2013_EMOTIONS[emotion_idx]
            emotion = self.EMOTION_MAPPING.get(fer_emotion, 'neutral')

            return emotion, confidence

        except Exception as e:
            print(f"TFLite inference error: {e}")
            return None, 0.0

    def _keras_inference(self, face_image):
        """Run inference with Keras model"""
        try:
            # Preprocess
            input_data = face_image.astype(np.float32) / 255.0
            input_data = np.expand_dims(input_data, axis=0)
            input_data = np.expand_dims(input_data, axis=-1)

            # Run inference
            predictions = self.model.predict(input_data, verbose=0)[0]
            emotion_idx = np.argmax(predictions)
            confidence = float(predictions[emotion_idx])

            # Map to emotion
            fer_emotion = self.FER2013_EMOTIONS[emotion_idx]
            emotion = self.EMOTION_MAPPING.get(fer_emotion, 'neutral')

            return emotion, confidence

        except Exception as e:
            print(f"Keras inference error: {e}")
            return None, 0.0

    def _simple_detection(self, face_image):
        """Simple fallback detection"""
        mean_val = np.mean(face_image)

        if mean_val < 85:
            return 'angry', 0.5
        elif mean_val > 170:
            return 'happy', 0.5
        else:
            return 'neutral', 0.3

    def get_current_emotion(self):
        """Get current emotion and confidence"""
        return self.current_emotion, self.confidence
    
    def get_camera_frame(self):
        """Get the latest camera frame for display
        
        Returns:
            numpy.ndarray: Latest camera frame, or None if no frame available
        """
        if self.capture is None or not self.is_running:
            return None
        
        # Try to read a fresh frame
        try:
            ret, frame = self.capture.read()
            if ret and frame is not None and frame.size > 0:
                return frame
        except Exception as e:
            print(f"⚠️ Error getting camera frame: {e}")
        
        return None
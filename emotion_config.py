"""
Configuration for emotion detection performance tuning
"""

import platform

# Detect if running on Raspberry Pi
def is_raspberry_pi():
    """Check if running on Raspberry Pi"""
    try:
        with open('/proc/device-tree/model', 'r') as f:
            if 'raspberry pi' in f.read().lower():
                return True
    except:
        pass
    return False

# Performance profiles
class PerformanceProfile:
    """Performance tuning profiles"""

    # Real-time profile (for desktop/laptop)
    REALTIME = {
        'camera_fps': 30,
        'camera_width': 640,
        'camera_height': 480,
        'frame_skip': 2,  # Process every 2nd frame
        'face_detection_interval': 3,  # Detect face every 3 frames
        'emotion_history_size': 5,  # Smaller buffer for faster response
        'detection_sleep': 0.03,  # ~33 FPS
        'scale_factor': 1.1,
        'min_neighbors': 5,
        'min_face_size': (30, 30),
    }

    # Balanced profile (good performance with decent responsiveness)
    BALANCED = {
        'camera_fps': 20,
        'camera_width': 640,
        'camera_height': 480,
        'frame_skip': 3,
        'face_detection_interval': 4,
        'emotion_history_size': 7,
        'detection_sleep': 0.04,  # ~25 FPS
        'scale_factor': 1.15,
        'min_neighbors': 4,
        'min_face_size': (35, 35),
    }

    # Raspberry Pi profile (optimized for limited resources)
    RASPBERRY_PI = {
        'camera_fps': 15,
        'camera_width': 480,
        'camera_height': 360,
        'frame_skip': 4,
        'face_detection_interval': 6,
        'emotion_history_size': 10,
        'detection_sleep': 0.05,  # ~20 FPS
        'scale_factor': 1.2,
        'min_neighbors': 3,
        'min_face_size': (40, 40),
    }

# Auto-select profile based on platform
if is_raspberry_pi():
    DEFAULT_PROFILE = PerformanceProfile.RASPBERRY_PI
    print("Detected Raspberry Pi - using optimized profile")
elif platform.system() == 'Darwin':  # macOS
    DEFAULT_PROFILE = PerformanceProfile.REALTIME
    print("Detected macOS - using real-time profile")
else:
    DEFAULT_PROFILE = PerformanceProfile.BALANCED
    print("Using balanced profile")

# You can override the profile here if needed
# For example, to force real-time mode:
# DEFAULT_PROFILE = PerformanceProfile.REALTIME

# Current active profile
ACTIVE_PROFILE = DEFAULT_PROFILE

# Camera Configuration
# Set to an integer (0, 1, etc.) for local USB camera
# Set to a URL string for IP camera (e.g., "http://172.26.126.41:8080/video")
CAMERA_SOURCE = 0  # MacBook built-in camera
# CAMERA_SOURCE = 1  # Default: Use /dev/video1 (local USB camera on Pi)
# CAMERA_SOURCE = "http://172.26.126.41:8080/video"  # IP Webcam from phone
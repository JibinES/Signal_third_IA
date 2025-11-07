# Real-Time Audio Spectrogram Visualizer with Emotion Detection

A powerful desktop application that combines real-time audio visualization with facial emotion detection and automatic music playback. The app analyzes your facial expressions and plays music that matches your emotional state.

## Features

### Audio Visualization
- Real-time microphone audio capture
- Live waveform visualization with 2-5 seconds history
- Scrolling spectrogram with time-frequency analysis
- Live spectrum analyzer
- Configurable FFT size (512, 1024, 2048, 4096 samples)
- Adjustable frequency range (50Hz - 20kHz)
- Logarithmic and linear frequency scales
- Adjustable sensitivity and color mapping
- 30+ FPS visualization update rate
- Low latency (<100ms)

### Emotion Detection
- Real-time facial emotion recognition via webcam
- Detects 7 emotions: Happy, Sad, Angry, Surprise, Fear, Disgust, Neutral
- Automatic music playback based on detected emotion
- Confidence scoring for emotion predictions
- Smooth emotion transitions with history buffering
- Performance-optimized profiles for different platforms

### Music Playback
- Emotion-based automatic music selection
- Customizable playlists for each emotion
- Smooth playback transitions
- Volume control and music management

## Requirements

- **Operating System**: macOS, Linux, or Raspberry Pi
- **Python**: 3.8 or later
- **Hardware**:
  - Microphone (built-in or external)
  - Webcam (for emotion detection)
  - Speakers/headphones

## Installation

### Quick Setup (Automated)

Run the setup script which handles all dependencies:

```bash
chmod +x setup.sh
./setup.sh
```

The script will:
1. Check for and install PortAudio (macOS only)
2. Verify Python 3 installation
3. Create a virtual environment
4. Install all Python dependencies

### Manual Setup

If you prefer manual installation:

#### 1. Install System Dependencies

**macOS:**
```bash
brew install portaudio
```

**Linux/Raspberry Pi:**
```bash
sudo apt-get update
sudo apt-get install portaudio19-dev python3-pyaudio
```

#### 2. Create Virtual Environment

```bash
python3 -m venv venv
source venv/bin/activate  # On Linux/macOS
# OR
venv\Scripts\activate  # On Windows
```

#### 3. Install Python Dependencies

```bash
pip install --upgrade pip
pip install -r requirements.txt
```

#### 4. Download Emotion Detection Model (Optional)

If the model file (`model.h5`) is not included, download it:

```bash
python download_model.py
```

## Usage

### Starting the Application

1. Activate the virtual environment:
```bash
source venv/bin/activate
```

2. Run the application:
```bash
python main.py
```

### Interface Overview

The application has two main tabs:

#### 1. Standard Visualizer
- **START/STOP**: Begin or end audio capture
- **Pause**: Freeze visualization without stopping capture
- **Clear**: Reset all buffers and displays
- **Input Device**: Select microphone source
- **FFT Size**: Adjust frequency resolution
- **Frequency Range**: Set visible frequency range
- **Scale**: Toggle between logarithmic and linear scales
- **Sensitivity**: Adjust spectrogram color mapping (dB range)

#### 2. Emotion-Based Visualizer
- **Start Detection**: Begin webcam capture and emotion analysis
- **Stop Detection**: End emotion detection
- **Play Music**: Manually trigger music playback for current emotion
- **Webcam Feed**: Shows live camera feed with face detection
- **Emotion Display**: Shows current detected emotion and confidence
- **Playlist**: Displays songs for the current emotion

### Permissions

On first run, you'll need to grant permissions:

**macOS:**
1. Microphone: System Preferences → Security & Privacy → Privacy → Microphone
2. Camera: System Preferences → Security & Privacy → Privacy → Camera
3. Enable permissions for Terminal or your Python IDE

**Linux:**
```bash
# Ensure your user is in the audio and video groups
sudo usermod -a -G audio,video $USER
```

## Configuration

### Camera Source

Edit `emotion_config.py` to change the camera source:

```python
# Built-in webcam (usually 0)
CAMERA_SOURCE = 0

# External USB webcam (usually 1)
CAMERA_SOURCE = 1

# IP camera (use your phone as webcam)
CAMERA_SOURCE = "http://192.168.1.100:8080/video"
```

### Music Playlists

Edit `playlists.json` to customize music for each emotion:

```json
{
  "happy": [
    {
      "title": "Happy Song",
      "file": "/path/to/happy_song.mp3"
    }
  ],
  "sad": [
    {
      "title": "Sad Song",
      "file": "/path/to/sad_song.mp3"
    }
  ],
  "angry": [
    {
      "title": "Angry Song",
      "file": "/path/to/angry_song.mp3"
    }
  ]
}
```

Supported emotions: `happy`, `sad`, `angry`, `surprise`, `fear`, `disgust`, `neutral`

### Performance Tuning

Three performance profiles are available in `emotion_config.py`:

- **REALTIME**: High FPS, best for modern desktops/laptops
- **BALANCED**: Good balance of performance and resource usage
- **RASPBERRY_PI**: Optimized for Raspberry Pi and limited resources

The application auto-detects your platform and selects the optimal profile.

## Project Architecture

```
main.py                 - Application entry point and controller
audio_capture.py        - PyAudio microphone input (threaded)
signal_processor.py     - FFT computation and signal processing
emotion_detector.py     - CNN-based facial emotion recognition
music_player.py         - Music playback management
music_playlist.py       - Playlist management for emotions
ui_components.py        - PyQt6 UI widgets and visualizations
emotion_ui.py           - Emotion detection UI components
config.py              - Audio visualization configuration
emotion_config.py      - Emotion detection configuration
qt_compat.py           - Qt compatibility layer
```

## Troubleshooting

### No Audio Input Devices Found
- Check that a microphone is connected
- Verify microphone permissions in System Preferences
- Try running: `python -c "import pyaudio; p=pyaudio.PyAudio(); print(p.get_device_count())"`

### Failed to Start Audio Capture
- Ensure no other application is using the microphone exclusively
- Try selecting a different input device from the dropdown
- Restart the application

### Camera Not Working
- Verify camera permissions in System Preferences
- Check camera index in `emotion_config.py`
- Test camera with: `python -c "import cv2; print(cv2.VideoCapture(0).isOpened())"`

### PyAudio Installation Fails (macOS)
```bash
# Make sure PortAudio is installed
brew install portaudio

# Try installing with explicit paths
pip install --global-option='build_ext' \
    --global-option='-I/opt/homebrew/include' \
    --global-option='-L/opt/homebrew/lib' \
    pyaudio
```

### TensorFlow Import Errors
If you're on Raspberry Pi, edit `requirements.txt` to use TensorFlow Lite instead of full TensorFlow:
```
# Comment this line:
# tensorflow>=2.13.0

# Uncomment this line:
tflite-runtime>=2.14.0
```

Then reinstall:
```bash
pip install -r requirements.txt
```

### Music Files Not Found
- Check that music file paths in `playlists.json` are correct
- Use absolute paths or paths relative to the project directory
- Ensure music files exist at the specified locations

### Low FPS or Performance Issues
- Try a different performance profile in `emotion_config.py`
- Reduce camera resolution or frame skip settings
- Close other resource-intensive applications
- Consider using TensorFlow Lite on resource-limited systems

## Technical Details

### Emotion Detection Model
- Architecture: Convolutional Neural Network (CNN)
- Training Dataset: FER2013
- Input: 48x48 grayscale face images
- Output: 7 emotion classes with confidence scores
- Face Detection: OpenCV Haar Cascades

### Audio Processing
- Sampling Rate: 44.1 kHz (configurable)
- FFT Window: Configurable (512-4096 samples)
- Spectrum Range: 50Hz - 20kHz
- Update Rate: 30+ FPS
- Processing: NumPy and SciPy for signal processing

## License

This project is provided as-is for educational and personal use.

## Credits

- Emotion detection model based on FER2013 dataset
- Audio visualization using PyQt6 and PyQtGraph
- Signal processing with NumPy and SciPy

"""
Configuration constants for Real-Time Audio Spectrogram Visualizer
"""

# Audio Configuration
SAMPLE_RATE = 44100  # Hz
CHUNK_SIZE = 2048  # samples (~46ms at 44.1kHz)
AUDIO_FORMAT = 'int16'  # 16-bit PCM
CHANNELS = 1  # Mono

# FFT Configuration
DEFAULT_FFT_SIZE = 2048
FFT_SIZE_OPTIONS = [512, 1024, 2048, 4096]
HOP_LENGTH = 512  # 25% overlap
WINDOW_TYPE = 'hann'

# Frequency Configuration
MIN_FREQUENCY = 20  # Hz
MAX_FREQUENCY = 20000  # Hz
DEFAULT_MIN_FREQ = 50  # Hz
DEFAULT_MAX_FREQ = 20000  # Hz

# Visualization Configuration
WAVEFORM_HISTORY_SECONDS = 3.0  # seconds
SPECTROGRAM_HISTORY_SECONDS = 12.0  # seconds
TARGET_FPS = 30
UPDATE_INTERVAL_MS = int(1000 / TARGET_FPS)  # ~33ms

# UI Configuration
WINDOW_WIDTH = 1200
WINDOW_HEIGHT = 800
WAVEFORM_HEIGHT_RATIO = 0.25
SPECTROGRAM_HEIGHT_RATIO = 0.55
CONTROL_HEIGHT_RATIO = 0.20

# Color Scheme (Apple-inspired dark mode)
BACKGROUND_COLOR = '#000000'
BACKGROUND_SECONDARY = '#1C1C1E'
FOREGROUND_COLOR = '#FFFFFF'
ACCENT_COLOR = '#0A84FF'  # Apple blue
SUCCESS_COLOR = '#30D158'  # Green
TEXT_COLOR = '#E5E5E7'
TEXT_SECONDARY = '#98989D'

# Spectrogram Configuration
COLORMAP = 'viridis'
DB_MIN = -80  # dB
DB_MAX = 0  # dB
SENSITIVITY_MIN = -100
SENSITIVITY_MAX = -20

# Performance Configuration
MAX_QUEUE_SIZE = 10  # Maximum audio chunks in queue
THREAD_TIMEOUT = 1.0  # seconds

# UI Style
BUTTON_STYLE = """
QPushButton {
    background-color: %s;
    color: %s;
    border: none;
    border-radius: 8px;
    padding: 12px 24px;
    font-size: 14px;
    font-weight: 600;
}
QPushButton:hover {
    background-color: %s;
}
QPushButton:pressed {
    background-color: %s;
}
QPushButton:disabled {
    background-color: #2C2C2E;
    color: #48484A;
}
""" % (ACCENT_COLOR, FOREGROUND_COLOR, '#0077ED', '#0066D6')

SLIDER_STYLE = """
QSlider::groove:horizontal {
    border: none;
    height: 4px;
    background: #2C2C2E;
    border-radius: 2px;
}
QSlider::handle:horizontal {
    background: %s;
    border: none;
    width: 16px;
    height: 16px;
    margin: -6px 0;
    border-radius: 8px;
}
QSlider::handle:horizontal:hover {
    background: #0077ED;
}
""" % (ACCENT_COLOR,)

COMBO_BOX_STYLE = """
QComboBox {
    background-color: #2C2C2E;
    color: %s;
    border: none;
    border-radius: 8px;
    padding: 8px 12px;
    font-size: 13px;
}
QComboBox:hover {
    background-color: #3A3A3C;
}
QComboBox::drop-down {
    border: none;
}
QComboBox QAbstractItemView {
    background-color: #2C2C2E;
    color: %s;
    selection-background-color: %s;
    border: none;
}
""" % (FOREGROUND_COLOR, FOREGROUND_COLOR, ACCENT_COLOR)

LABEL_STYLE = """
QLabel {
    color: %s;
    font-size: 13px;
    font-weight: 500;
}
""" % (TEXT_COLOR,)

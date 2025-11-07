"""
UI components for the Audio Spectrogram Visualizer
"""

from qt_compat import (QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
                        QPushButton, QSlider, QLabel, QComboBox, QFrame, QStackedWidget,
                        Qt, QTimer, pyqtSignal, QPalette, QColor, QFont)
import pyqtgraph as pg
import numpy as np
import config
from emotion_ui import EmotionVisualizerPage


class SpectrogramVisualizerUI(QMainWindow):
    """Main window for the spectrogram visualizer"""

    # Signals
    start_clicked = pyqtSignal()
    stop_clicked = pyqtSignal()
    pause_clicked = pyqtSignal(bool)  # True = paused, False = resumed
    clear_clicked = pyqtSignal()
    device_changed = pyqtSignal(int)
    fft_size_changed = pyqtSignal(int)
    freq_range_changed = pyqtSignal(float, float)
    scale_changed = pyqtSignal(bool)  # True = log, False = linear
    sensitivity_changed = pyqtSignal(float, float)
    page_changed = pyqtSignal(int)  # Page index changed

    def __init__(self):
        super().__init__()
        self.is_running = False
        self.is_paused = False
        self.is_log_scale = True
        self.init_ui()

    def init_ui(self):
        """Initialize the user interface"""
        self.setWindowTitle("Audio Spectrogram Visualizer")
        self.setGeometry(100, 100, config.WINDOW_WIDTH, config.WINDOW_HEIGHT)

        # Set dark theme
        self.set_dark_theme()

        # Create central widget
        central_widget = QWidget()
        self.setCentralWidget(central_widget)

        # Main layout
        main_layout = QVBoxLayout(central_widget)
        main_layout.setSpacing(15)
        main_layout.setContentsMargins(20, 20, 20, 20)

        # Header with title and page selector
        header_layout = QHBoxLayout()

        # Title
        title_label = QLabel("Audio Spectrogram Visualizer")
        title_label.setStyleSheet("""
            QLabel {
                color: #FFFFFF;
                font-size: 24px;
                font-weight: 700;
                padding: 10px 0;
            }
        """)
        header_layout.addWidget(title_label)

        header_layout.addStretch()

        # Page selector
        page_selector_label = QLabel("Mode:")
        page_selector_label.setStyleSheet(config.LABEL_STYLE)
        header_layout.addWidget(page_selector_label)

        self.page_selector = QComboBox()
        self.page_selector.setStyleSheet(config.COMBO_BOX_STYLE)
        self.page_selector.addItems(["Standard Visualizer", "Emotion-Based Visualizer"])
        self.page_selector.currentIndexChanged.connect(self._on_page_changed)
        self.page_selector.setMinimumWidth(250)
        header_layout.addWidget(self.page_selector)

        main_layout.addLayout(header_layout)

        # Create stacked widget for pages
        self.stacked_widget = QStackedWidget()

        # Page 0: Standard Visualizer
        standard_page = QWidget()
        standard_layout = QVBoxLayout(standard_page)
        standard_layout.setSpacing(15)
        standard_layout.setContentsMargins(0, 0, 0, 0)

        # Create visualizations for standard page
        self.create_waveform_widget()
        self.create_spectrum_widget()
        self.create_spectrogram_widget()

        standard_layout.addWidget(self.waveform_widget, stretch=15)
        standard_layout.addWidget(self.spectrum_widget, stretch=35)
        standard_layout.addWidget(self.spectrogram_widget, stretch=35)

        # Create control panel
        control_panel = self.create_control_panel()
        standard_layout.addWidget(control_panel, stretch=20)

        self.stacked_widget.addWidget(standard_page)

        # Page 1: Emotion-Based Visualizer
        self.emotion_page = EmotionVisualizerPage()
        self.stacked_widget.addWidget(self.emotion_page)

        main_layout.addWidget(self.stacked_widget)

    def set_dark_theme(self):
        """Apply Apple-inspired dark theme"""
        palette = QPalette()
        palette.setColor(QPalette.ColorRole.Window, QColor(config.BACKGROUND_COLOR))
        palette.setColor(QPalette.ColorRole.WindowText, QColor(config.FOREGROUND_COLOR))
        palette.setColor(QPalette.ColorRole.Base, QColor(config.BACKGROUND_SECONDARY))
        palette.setColor(QPalette.ColorRole.Text, QColor(config.TEXT_COLOR))
        self.setPalette(palette)

        # Set default font
        font = QFont("SF Pro Display", 13)
        if not font.exactMatch():
            font = QFont("Inter", 13)
        if not font.exactMatch():
            font = QFont("Segoe UI", 13)
        self.setFont(font)

    def create_waveform_widget(self):
        """Create waveform visualization widget"""
        self.waveform_widget = pg.PlotWidget()
        self.waveform_widget.setBackground(config.BACKGROUND_SECONDARY)
        self.waveform_widget.setTitle("Waveform", color=config.TEXT_COLOR, size="14pt")
        self.waveform_widget.setLabel('left', 'Amplitude', color=config.TEXT_COLOR)
        self.waveform_widget.setLabel('bottom', 'Time (s)', color=config.TEXT_COLOR)
        self.waveform_widget.setYRange(-1.0, 1.0)
        self.waveform_widget.showGrid(x=True, y=True, alpha=0.2)

        # Create waveform plot
        self.waveform_plot = self.waveform_widget.plot(
            pen=pg.mkPen(color=config.ACCENT_COLOR, width=2)
        )

        # Peak amplitude label
        self.peak_label = pg.TextItem(color=config.TEXT_SECONDARY, anchor=(1, 0))
        self.waveform_widget.addItem(self.peak_label)
        self.peak_label.setPos(0, 0.9)

    def create_spectrum_widget(self):
        """Create frequency spectrum visualization widget"""
        self.spectrum_widget = pg.PlotWidget()
        self.spectrum_widget.setBackground(config.BACKGROUND_SECONDARY)
        self.spectrum_widget.setTitle("Frequency Spectrum", color=config.TEXT_COLOR, size="14pt")
        self.spectrum_widget.setLabel('left', 'Magnitude (dB)', color=config.TEXT_COLOR)
        self.spectrum_widget.setLabel('bottom', 'Frequency (Hz)', color=config.TEXT_COLOR)
        self.spectrum_widget.showGrid(x=True, y=True, alpha=0.2)
        self.spectrum_widget.setLogMode(x=False, y=False)

        # Create spectrum plot with gradient pen
        self.spectrum_plot = self.spectrum_widget.plot(
            pen=pg.mkPen(color=config.ACCENT_COLOR, width=2)
        )

        # Enable auto-range for better visualization
        self.spectrum_widget.enableAutoRange()

    def create_spectrogram_widget(self):
        """Create spectrogram visualization widget"""
        self.spectrogram_widget = pg.PlotWidget()
        self.spectrogram_widget.setBackground(config.BACKGROUND_SECONDARY)
        self.spectrogram_widget.setTitle("Spectrogram", color=config.TEXT_COLOR, size="14pt")
        self.spectrogram_widget.setLabel('left', 'Frequency (Hz)', color=config.TEXT_COLOR)
        self.spectrogram_widget.setLabel('bottom', 'Time', color=config.TEXT_COLOR)

        # Create image item for spectrogram
        self.spectrogram_img = pg.ImageItem()
        self.spectrogram_widget.addItem(self.spectrogram_img)

        # Set colormap (viridis)
        colormap = pg.colormap.get(config.COLORMAP)
        self.spectrogram_img.setLookupTable(colormap.getLookupTable())

    def create_control_panel(self) -> QWidget:
        """Create control panel with buttons and sliders"""
        panel = QFrame()
        panel.setStyleSheet(f"""
            QFrame {{
                background-color: {config.BACKGROUND_SECONDARY};
                border-radius: 12px;
                padding: 15px;
            }}
        """)

        layout = QVBoxLayout(panel)
        layout.setSpacing(15)

        # Button row
        button_row = QHBoxLayout()
        button_row.setSpacing(10)

        # Start/Stop button
        self.start_button = QPushButton("START")
        self.start_button.setStyleSheet(config.BUTTON_STYLE)
        self.start_button.setMinimumSize(120, 50)
        self.start_button.clicked.connect(self._on_start_stop_clicked)
        button_row.addWidget(self.start_button)

        # Pause button
        self.pause_button = QPushButton("Pause")
        self.pause_button.setStyleSheet(config.BUTTON_STYLE)
        self.pause_button.setEnabled(False)
        self.pause_button.clicked.connect(self._on_pause_clicked)
        button_row.addWidget(self.pause_button)

        # Clear button
        self.clear_button = QPushButton("Clear")
        self.clear_button.setStyleSheet(config.BUTTON_STYLE)
        self.clear_button.clicked.connect(self._on_clear_clicked)
        button_row.addWidget(self.clear_button)

        # Status indicator
        self.status_indicator = QLabel("●")
        self.status_indicator.setStyleSheet(f"""
            QLabel {{
                color: {config.TEXT_SECONDARY};
                font-size: 20px;
            }}
        """)
        button_row.addWidget(self.status_indicator)

        button_row.addStretch()

        layout.addLayout(button_row)

        # Settings row 1: Device and FFT size
        settings_row1 = QHBoxLayout()
        settings_row1.setSpacing(15)

        # Device selector
        device_label = QLabel("Input Device:")
        device_label.setStyleSheet(config.LABEL_STYLE)
        self.device_combo = QComboBox()
        self.device_combo.setStyleSheet(config.COMBO_BOX_STYLE)
        self.device_combo.currentIndexChanged.connect(self._on_device_changed)
        settings_row1.addWidget(device_label)
        settings_row1.addWidget(self.device_combo, stretch=1)

        # FFT size selector
        fft_label = QLabel("FFT Size:")
        fft_label.setStyleSheet(config.LABEL_STYLE)
        self.fft_combo = QComboBox()
        self.fft_combo.setStyleSheet(config.COMBO_BOX_STYLE)
        for size in config.FFT_SIZE_OPTIONS:
            self.fft_combo.addItem(str(size))
        self.fft_combo.setCurrentText(str(config.DEFAULT_FFT_SIZE))
        self.fft_combo.currentTextChanged.connect(self._on_fft_changed)
        settings_row1.addWidget(fft_label)
        settings_row1.addWidget(self.fft_combo, stretch=1)

        layout.addLayout(settings_row1)

        # Settings row 2: Frequency range and scale
        settings_row2 = QHBoxLayout()
        settings_row2.setSpacing(15)

        # Frequency range
        freq_label = QLabel("Frequency Range:")
        freq_label.setStyleSheet(config.LABEL_STYLE)
        settings_row2.addWidget(freq_label)

        self.freq_min_label = QLabel(f"{config.DEFAULT_MIN_FREQ} Hz")
        self.freq_min_label.setStyleSheet(config.LABEL_STYLE)
        self.freq_min_label.setMinimumWidth(80)
        settings_row2.addWidget(self.freq_min_label)

        self.freq_slider = QSlider(Qt.Orientation.Horizontal)
        self.freq_slider.setStyleSheet(config.SLIDER_STYLE)
        self.freq_slider.setMinimum(20)
        self.freq_slider.setMaximum(20000)
        self.freq_slider.setValue(config.DEFAULT_MAX_FREQ)
        self.freq_slider.valueChanged.connect(self._on_freq_changed)
        settings_row2.addWidget(self.freq_slider, stretch=1)

        self.freq_max_label = QLabel(f"{config.DEFAULT_MAX_FREQ} Hz")
        self.freq_max_label.setStyleSheet(config.LABEL_STYLE)
        self.freq_max_label.setMinimumWidth(80)
        settings_row2.addWidget(self.freq_max_label)

        # Scale selector
        scale_label = QLabel("Scale:")
        scale_label.setStyleSheet(config.LABEL_STYLE)
        self.scale_combo = QComboBox()
        self.scale_combo.setStyleSheet(config.COMBO_BOX_STYLE)
        self.scale_combo.addItems(["Logarithmic", "Linear"])
        self.scale_combo.currentTextChanged.connect(self._on_scale_changed)
        settings_row2.addWidget(scale_label)
        settings_row2.addWidget(self.scale_combo)

        layout.addLayout(settings_row2)

        # Settings row 3: Sensitivity
        settings_row3 = QHBoxLayout()
        settings_row3.setSpacing(15)

        sens_label = QLabel("Sensitivity:")
        sens_label.setStyleSheet(config.LABEL_STYLE)
        settings_row3.addWidget(sens_label)

        self.sensitivity_slider = QSlider(Qt.Orientation.Horizontal)
        self.sensitivity_slider.setStyleSheet(config.SLIDER_STYLE)
        self.sensitivity_slider.setMinimum(config.SENSITIVITY_MIN)
        self.sensitivity_slider.setMaximum(config.SENSITIVITY_MAX)
        self.sensitivity_slider.setValue(config.DB_MIN)
        self.sensitivity_slider.valueChanged.connect(self._on_sensitivity_changed)
        settings_row3.addWidget(self.sensitivity_slider, stretch=1)

        self.sensitivity_label = QLabel(f"{config.DB_MIN} dB")
        self.sensitivity_label.setStyleSheet(config.LABEL_STYLE)
        self.sensitivity_label.setMinimumWidth(80)
        settings_row3.addWidget(self.sensitivity_label)

        layout.addLayout(settings_row3)

        return panel

    def _on_start_stop_clicked(self):
        """Handle start/stop button click"""
        if self.is_running:
            self.stop_clicked.emit()
            self.is_running = False
            self.start_button.setText("START")
            self.pause_button.setEnabled(False)
            self.status_indicator.setStyleSheet(f"QLabel {{ color: {config.TEXT_SECONDARY}; font-size: 20px; }}")
        else:
            self.start_clicked.emit()
            self.is_running = True
            self.start_button.setText("STOP")
            self.pause_button.setEnabled(True)
            self.status_indicator.setStyleSheet(f"QLabel {{ color: {config.SUCCESS_COLOR}; font-size: 20px; }}")

    def _on_pause_clicked(self):
        """Handle pause button click"""
        self.is_paused = not self.is_paused
        if self.is_paused:
            self.pause_button.setText("Resume")
            self.pause_clicked.emit(True)
        else:
            self.pause_button.setText("Pause")
            self.pause_clicked.emit(False)

    def _on_clear_clicked(self):
        """Handle clear button click"""
        self.clear_clicked.emit()

    def _on_device_changed(self, index):
        """Handle device selection change"""
        if index >= 0:
            self.device_changed.emit(index)

    def _on_fft_changed(self, text):
        """Handle FFT size change"""
        try:
            fft_size = int(text)
            self.fft_size_changed.emit(fft_size)
        except ValueError:
            pass

    def _on_freq_changed(self, value):
        """Handle frequency range change"""
        self.freq_max_label.setText(f"{value} Hz")
        self.freq_range_changed.emit(config.DEFAULT_MIN_FREQ, value)

    def _on_scale_changed(self, text):
        """Handle scale change"""
        is_log = (text == "Logarithmic")
        self.is_log_scale = is_log
        self.scale_changed.emit(is_log)

    def _on_sensitivity_changed(self, value):
        """Handle sensitivity change"""
        self.sensitivity_label.setText(f"{value} dB")
        self.sensitivity_changed.emit(value, config.DB_MAX)

    def _on_page_changed(self, index):
        """Handle page selection change"""
        self.stacked_widget.setCurrentIndex(index)
        self.page_changed.emit(index)
        print(f"Switched to page: {index}")

    def update_waveform(self, time_data, amplitude_data, peak_amplitude):
        """Update waveform display"""
        if len(time_data) > 0:
            self.waveform_plot.setData(time_data, amplitude_data)
            self.peak_label.setText(f"Peak: {peak_amplitude:.3f}")

    def update_spectrum(self, frequencies, magnitudes):
        """Update frequency spectrum display"""
        if len(frequencies) > 0 and len(magnitudes) > 0:
            self.spectrum_plot.setData(frequencies, magnitudes)

    def update_spectrogram(self, spectrogram_data, frequencies, time_extent):
        """Update spectrogram display"""
        if spectrogram_data.size > 0:
            self.spectrogram_img.setImage(
                spectrogram_data,
                autoLevels=False,
                levels=[0, 1]
            )

            # Set scale and position
            height, width = spectrogram_data.shape
            if height > 0 and width > 0:
                freq_min = frequencies[0] if len(frequencies) > 0 else 0
                freq_max = frequencies[-1] if len(frequencies) > 0 else 1

                # Set proper scaling
                self.spectrogram_img.setRect(0, freq_min, width, freq_max - freq_min)

    def populate_devices(self, devices):
        """Populate device combo box"""
        self.device_combo.clear()
        for device in devices:
            self.device_combo.addItem(device['name'], device['index'])

    def show_error(self, message: str):
        """Display error message"""
        error_label = QLabel(message)
        error_label.setStyleSheet(f"""
            QLabel {{
                color: #FF453A;
                font-size: 14px;
                padding: 10px;
                background-color: {config.BACKGROUND_SECONDARY};
                border-radius: 8px;
            }}
        """)
        # Add to status bar or show as dialog
        self.statusBar().showMessage(message, 5000)

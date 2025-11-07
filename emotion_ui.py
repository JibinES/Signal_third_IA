"""
UI components for Emotion-Based Music Visualizer
"""

from qt_compat import (QWidget, QVBoxLayout, QHBoxLayout, QPushButton,
                        QLabel, QListWidget, QFrame, QSizePolicy,
                        Qt, pyqtSignal, QTimer, QImage, QPixmap, QFont)
import pyqtgraph as pg
import numpy as np
import cv2
import config


class EmotionVisualizerPage(QWidget):
    """Emotion-based music visualizer page"""

    # Signals
    start_detection_clicked = pyqtSignal()
    stop_detection_clicked = pyqtSignal()
    play_music_clicked = pyqtSignal(str)  # emotion

    def __init__(self):
        super().__init__()
        self.current_emotion = 'neutral'
        self.is_detecting = False
        self.init_ui()

    def init_ui(self):
        """Initialize the emotion visualizer UI"""
        main_layout = QVBoxLayout(self)
        main_layout.setSpacing(15)
        main_layout.setContentsMargins(20, 20, 20, 20)

        # Title
        title_label = QLabel("Emotion-Based Music Visualizer")
        title_label.setStyleSheet("""
            QLabel {
                color: #FFFFFF;
                font-size: 22px;
                font-weight: 700;
                padding: 10px 0;
            }
        """)
        title_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        main_layout.addWidget(title_label)

        # Top section: Webcam + Emotion info
        top_section = QHBoxLayout()
        top_section.setSpacing(15)

        # Webcam view
        webcam_frame = QFrame()
        webcam_frame.setStyleSheet(f"""
            QFrame {{
                background-color: {config.BACKGROUND_SECONDARY};
                border-radius: 12px;
                padding: 15px;
            }}
        """)
        webcam_layout = QVBoxLayout(webcam_frame)

        webcam_label = QLabel("Webcam Feed")
        webcam_label.setStyleSheet("color: #FFFFFF; font-size: 16px; font-weight: 600;")
        webcam_layout.addWidget(webcam_label)

        self.webcam_display = QLabel()
        self.webcam_display.setMinimumSize(480, 360)
        self.webcam_display.setMaximumSize(640, 480)
        self.webcam_display.setStyleSheet("background-color: #000000; border-radius: 8px;")
        self.webcam_display.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.webcam_display.setText("No camera feed")
        self.webcam_display.setScaledContents(True)
        webcam_layout.addWidget(self.webcam_display)

        # Control buttons
        button_layout = QHBoxLayout()
        self.start_camera_btn = QPushButton("Start Camera")
        self.start_camera_btn.setStyleSheet(config.BUTTON_STYLE)
        self.start_camera_btn.clicked.connect(self._on_start_camera)
        button_layout.addWidget(self.start_camera_btn)

        self.stop_camera_btn = QPushButton("Stop Camera")
        self.stop_camera_btn.setStyleSheet(config.BUTTON_STYLE)
        self.stop_camera_btn.setEnabled(False)
        self.stop_camera_btn.clicked.connect(self._on_stop_camera)
        button_layout.addWidget(self.stop_camera_btn)

        webcam_layout.addLayout(button_layout)

        top_section.addWidget(webcam_frame, stretch=2)

        # Emotion info panel
        emotion_panel = QFrame()
        emotion_panel.setStyleSheet(f"""
            QFrame {{
                background-color: {config.BACKGROUND_SECONDARY};
                border-radius: 12px;
                padding: 15px;
            }}
        """)
        emotion_layout = QVBoxLayout(emotion_panel)

        emotion_title = QLabel("Detected Emotion")
        emotion_title.setStyleSheet("color: #FFFFFF; font-size: 16px; font-weight: 600;")
        emotion_layout.addWidget(emotion_title)

        self.emotion_label = QLabel("NEUTRAL")
        self.emotion_label.setStyleSheet("""
            QLabel {
                color: #FFFFFF;
                font-size: 48px;
                font-weight: 700;
                padding: 20px;
            }
        """)
        self.emotion_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        emotion_layout.addWidget(self.emotion_label)

        self.confidence_label = QLabel("Confidence: 0%")
        self.confidence_label.setStyleSheet("color: #A0A0A0; font-size: 14px;")
        self.confidence_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        emotion_layout.addWidget(self.confidence_label)

        # Playlist section
        playlist_title = QLabel("Suggested Playlist")
        playlist_title.setStyleSheet("color: #FFFFFF; font-size: 14px; font-weight: 600; margin-top: 20px;")
        emotion_layout.addWidget(playlist_title)

        self.playlist_widget = QListWidget()
        self.playlist_widget.setStyleSheet(f"""
            QListWidget {{
                background-color: {config.BACKGROUND_COLOR};
                color: {config.TEXT_COLOR};
                border: none;
                border-radius: 8px;
                padding: 5px;
                font-size: 12px;
            }}
            QListWidget::item {{
                padding: 8px;
                border-bottom: 1px solid #333333;
            }}
            QListWidget::item:selected {{
                background-color: {config.ACCENT_COLOR};
            }}
        """)
        emotion_layout.addWidget(self.playlist_widget)

        self.play_btn = QPushButton("Play Selected Song")
        self.play_btn.setStyleSheet(config.BUTTON_STYLE)
        self.play_btn.clicked.connect(self._on_play_music)
        emotion_layout.addWidget(self.play_btn)

        top_section.addWidget(emotion_panel, stretch=1)

        main_layout.addLayout(top_section, stretch=40)

        # Visualization section
        viz_layout = QHBoxLayout()
        viz_layout.setSpacing(10)

        # Waveform
        self.waveform_widget = pg.PlotWidget()
        self.waveform_widget.setBackground(config.BACKGROUND_SECONDARY)
        self.waveform_widget.setTitle("Waveform", color=config.TEXT_COLOR, size="12pt")
        self.waveform_widget.setLabel('left', 'Amplitude', color=config.TEXT_COLOR)
        self.waveform_widget.setLabel('bottom', 'Time (s)', color=config.TEXT_COLOR)
        self.waveform_widget.setYRange(-1.0, 1.0)
        self.waveform_widget.showGrid(x=True, y=True, alpha=0.2)
        self.waveform_plot = self.waveform_widget.plot(pen=pg.mkPen(color='#00FF00', width=2))
        viz_layout.addWidget(self.waveform_widget)

        # Spectrum
        self.spectrum_widget = pg.PlotWidget()
        self.spectrum_widget.setBackground(config.BACKGROUND_SECONDARY)
        self.spectrum_widget.setTitle("Spectrum", color=config.TEXT_COLOR, size="12pt")
        self.spectrum_widget.setLabel('left', 'Magnitude (dB)', color=config.TEXT_COLOR)
        self.spectrum_widget.setLabel('bottom', 'Frequency (Hz)', color=config.TEXT_COLOR)
        self.spectrum_widget.showGrid(x=True, y=True, alpha=0.2)
        self.spectrum_plot = self.spectrum_widget.plot(pen=pg.mkPen(color='#00FF00', width=2))
        viz_layout.addWidget(self.spectrum_widget)

        # Spectrogram
        self.spectrogram_widget = pg.PlotWidget()
        self.spectrogram_widget.setBackground(config.BACKGROUND_SECONDARY)
        self.spectrogram_widget.setTitle("Spectrogram", color=config.TEXT_COLOR, size="12pt")
        self.spectrogram_widget.setLabel('left', 'Frequency (Hz)', color=config.TEXT_COLOR)
        self.spectrogram_widget.setLabel('bottom', 'Time', color=config.TEXT_COLOR)
        self.spectrogram_img = pg.ImageItem()
        self.spectrogram_widget.addItem(self.spectrogram_img)

        # Set initial colormap (will change based on emotion)
        self._update_colormap('neutral')

        viz_layout.addWidget(self.spectrogram_widget)

        main_layout.addLayout(viz_layout, stretch=60)

    def _on_start_camera(self):
        """Handle start camera button"""
        self.is_detecting = True
        self.start_camera_btn.setEnabled(False)
        self.stop_camera_btn.setEnabled(True)
        self.start_detection_clicked.emit()

    def _on_stop_camera(self):
        """Handle stop camera button"""
        self.is_detecting = False
        self.start_camera_btn.setEnabled(True)
        self.stop_camera_btn.setEnabled(False)
        self.webcam_display.setText("No camera feed")
        self.stop_detection_clicked.emit()

    def _on_play_music(self):
        """Handle play music button"""
        self.play_music_clicked.emit(self.current_emotion)

    def update_webcam_frame(self, frame):
        """Update webcam display with new frame"""
        if frame is not None:
            # Convert BGR (OpenCV) to RGB
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            h, w, ch = rgb_frame.shape
            bytes_per_line = ch * w
            qt_image = QImage(rgb_frame.data, w, h, bytes_per_line, QImage.Format.Format_RGB888)
            pixmap = QPixmap.fromImage(qt_image)

            # Scale to fit label
            scaled_pixmap = pixmap.scaled(
                self.webcam_display.size(),
                Qt.AspectRatioMode.KeepAspectRatio,
                Qt.TransformationMode.SmoothTransformation
            )
            self.webcam_display.setPixmap(scaled_pixmap)

    def update_emotion(self, emotion, confidence):
        """Update emotion display and colormap"""
        self.current_emotion = emotion
        self.emotion_label.setText(emotion.upper())
        self.confidence_label.setText(f"Confidence: {confidence*100:.1f}%")

        # Update emotion label color
        color = self._get_emotion_color(emotion)
        self.emotion_label.setStyleSheet(f"""
            QLabel {{
                color: {color};
                font-size: 48px;
                font-weight: 700;
                padding: 20px;
            }}
        """)

        # Update visualization colors
        self._update_colormap(emotion)
        self._update_plot_colors(emotion)

    def update_playlist(self, songs):
        """Update playlist display"""
        self.playlist_widget.clear()
        for song in songs:
            self.playlist_widget.addItem(song['title'])

    def _get_emotion_color(self, emotion):
        """Get color hex for emotion"""
        colors = {
            'happy': '#00FF00',    # Green
            'sad': '#FFA500',      # Orange
            'angry': '#FF0000',    # Red
            'neutral': '#FFFFFF'   # White
        }
        return colors.get(emotion, '#FFFFFF')

    def _update_colormap(self, emotion):
        """Update spectrogram colormap based on emotion"""
        if emotion == 'happy':
            # Green colormap
            colors = np.array([[0, 0, 0], [0, 255, 0]], dtype=np.uint8)
        elif emotion == 'sad':
            # Orange colormap
            colors = np.array([[0, 0, 0], [255, 165, 0]], dtype=np.uint8)
        elif emotion == 'angry':
            # Red colormap
            colors = np.array([[0, 0, 0], [255, 0, 0]], dtype=np.uint8)
        else:
            # Default viridis
            colormap = pg.colormap.get('viridis')
            self.spectrogram_img.setLookupTable(colormap.getLookupTable())
            return

        # Create lookup table
        positions = np.linspace(0, 1, len(colors))
        colormap = pg.ColorMap(positions, colors)
        self.spectrogram_img.setLookupTable(colormap.getLookupTable())

    def _update_plot_colors(self, emotion):
        """Update waveform and spectrum plot colors"""
        color = self._get_emotion_color(emotion)
        self.waveform_plot.setPen(pg.mkPen(color=color, width=2))
        self.spectrum_plot.setPen(pg.mkPen(color=color, width=2))

    def update_waveform(self, time_data, amplitude_data):
        """Update waveform display"""
        if len(time_data) > 0:
            self.waveform_plot.setData(time_data, amplitude_data)

    def update_spectrum(self, frequencies, magnitudes):
        """Update spectrum display"""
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
                self.spectrogram_img.setRect(0, freq_min, width, freq_max - freq_min)

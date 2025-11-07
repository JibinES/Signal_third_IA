#!/usr/bin/env python3
"""
Real-Time Audio Spectrogram Visualizer
Main application entry point
"""

import sys
from qt_compat import QApplication, QTimer
import numpy as np

from ui_components import SpectrogramVisualizerUI
from audio_capture import AudioCapture
from signal_processor import SignalProcessor
from emotion_detector import EmotionDetector
from music_playlist import MusicPlaylist
from music_player import MusicPlayer
import config

# Import camera configuration
try:
    from emotion_config import CAMERA_SOURCE
except ImportError:
    CAMERA_SOURCE = 1  # Default to local camera


class SpectrogramApp:
    """Main application controller"""

    def __init__(self):
        # Create Qt application
        self.app = QApplication(sys.argv)

        # Create UI
        self.ui = SpectrogramVisualizerUI()

        # Create audio capture and signal processor
        self.audio_capture = AudioCapture()
        self.signal_processor = SignalProcessor()

        # Create emotion detector and playlist manager
        self.emotion_detector = EmotionDetector()
        self.music_playlist = MusicPlaylist()
        self.music_player = MusicPlayer()  # Add music player

        # State
        self.is_paused = False
        self.current_device_index = None
        self.min_freq = config.DEFAULT_MIN_FREQ
        self.max_freq = config.DEFAULT_MAX_FREQ
        self.is_log_scale = True
        self.current_page = 0  # 0 = standard, 1 = emotion-based
        self.current_emotion = 'neutral'
        self.last_played_emotion = None  # Track last emotion for music changes

        # Connect signals
        self.connect_signals()

        # Setup update timer
        self.update_timer = QTimer()
        self.update_timer.timeout.connect(self.update_visualizations)
        self.update_timer.setInterval(config.UPDATE_INTERVAL_MS)

        # Setup emotion update timer
        self.emotion_timer = QTimer()
        self.emotion_timer.timeout.connect(self.update_emotion)
        self.emotion_timer.setInterval(100)  # Update emotion at 10 Hz

        # Initialize
        self.initialize()

    def connect_signals(self):
        """Connect UI signals to handlers"""
        # Standard page signals
        self.ui.start_clicked.connect(self.on_start)
        self.ui.stop_clicked.connect(self.on_stop)
        self.ui.pause_clicked.connect(self.on_pause)
        self.ui.clear_clicked.connect(self.on_clear)
        self.ui.device_changed.connect(self.on_device_changed)
        self.ui.fft_size_changed.connect(self.on_fft_size_changed)
        self.ui.freq_range_changed.connect(self.on_freq_range_changed)
        self.ui.scale_changed.connect(self.on_scale_changed)
        self.ui.sensitivity_changed.connect(self.on_sensitivity_changed)
        self.ui.page_changed.connect(self.on_page_changed)

        # Emotion page signals
        self.ui.emotion_page.start_detection_clicked.connect(self.on_start_emotion_detection)
        self.ui.emotion_page.stop_detection_clicked.connect(self.on_stop_emotion_detection)
        self.ui.emotion_page.play_music_clicked.connect(self.on_play_music)

    def initialize(self):
        """Initialize application"""
        # Set error callback
        self.audio_capture.set_error_callback(self.on_audio_error)

        # Populate devices
        devices = self.audio_capture.get_device_list()
        if devices:
            self.ui.populate_devices(devices)
            self.current_device_index = self.audio_capture.get_default_device_index()
        else:
            self.ui.show_error("No audio input devices found")

        # Show UI
        self.ui.show()

    def on_start(self):
        """Handle start button click"""
        # Start audio capture
        success = self.audio_capture.start(self.current_device_index)

        if success:
            # Start update timer
            self.update_timer.start()
            print("Audio capture started")
        else:
            self.ui.show_error("Failed to start audio capture. Check microphone permissions.")

    def on_stop(self):
        """Handle stop button click"""
        # Stop audio capture
        self.audio_capture.stop()

        # Stop update timer
        self.update_timer.stop()

        # Stop music if playing
        if hasattr(self, 'music_player'):
            self.music_player.stop()

        print("Audio capture stopped")

    def on_pause(self, is_paused: bool):
        """Handle pause button click"""
        self.is_paused = is_paused
        if is_paused:
            print("Visualization paused")
        else:
            print("Visualization resumed")

    def on_clear(self):
        """Handle clear button click"""
        self.signal_processor.clear_buffers()
        print("Buffers cleared")

    def on_device_changed(self, index: int):
        """Handle device selection change"""
        device_data = self.ui.device_combo.itemData(index)
        if device_data is not None:
            self.current_device_index = device_data
            print(f"Selected device: {self.ui.device_combo.itemText(index)}")

            # If currently running, restart with new device
            if self.audio_capture.is_running:
                self.on_stop()
                self.on_start()

    def on_fft_size_changed(self, fft_size: int):
        """Handle FFT size change"""
        self.signal_processor.set_fft_size(fft_size)
        print(f"FFT size changed to: {fft_size}")

    def on_freq_range_changed(self, min_freq: float, max_freq: float):
        """Handle frequency range change"""
        self.min_freq = min_freq
        self.max_freq = max_freq

    def on_scale_changed(self, is_log: bool):
        """Handle scale change"""
        self.is_log_scale = is_log
        scale_type = "Logarithmic" if is_log else "Linear"
        print(f"Scale changed to: {scale_type}")

    def on_sensitivity_changed(self, db_min: float, db_max: float):
        """Handle sensitivity change"""
        self.signal_processor.set_sensitivity(db_min, db_max)

    def on_audio_error(self, error_message: str):
        """Handle audio capture errors"""
        self.ui.show_error(error_message)
        print(f"Audio error: {error_message}")

    def on_page_changed(self, page_index: int):
        """Handle page change"""
        self.current_page = page_index
        print(f"Switched to page: {page_index}")

        # Stop current activities when switching pages
        if page_index == 0:
            # Switched to standard visualizer
            if self.emotion_detector.is_running:
                self.emotion_detector.stop()
                self.emotion_timer.stop()
        elif page_index == 1:
            # Switched to emotion-based visualizer
            pass

    def on_start_emotion_detection(self):
        """Handle start emotion detection"""
        success = self.emotion_detector.start(CAMERA_SOURCE)
        if success:
            self.emotion_timer.start()
            print("Emotion detection started")

            # Also start audio capture for visualization
            if not self.audio_capture.is_running:
                self.audio_capture.start(self.current_device_index)
                self.update_timer.start()
        else:
            self.ui.show_error("Failed to start camera")

    def on_stop_emotion_detection(self):
        """Handle stop emotion detection"""
        self.emotion_detector.stop()
        self.emotion_timer.stop()

        # Stop music when emotion detection stops
        if hasattr(self, 'music_player'):
            self.music_player.stop()
            self.last_played_emotion = None

        print("Emotion detection stopped")

    def on_play_music(self, emotion: str):
        """Handle play music request (manual trigger from UI)"""
        print(f"Manual play music requested for emotion: {emotion}")
        self.play_emotion_music(emotion)
        self.last_played_emotion = emotion

    def play_emotion_music(self, emotion):
        """Automatically play music based on detected emotion"""
        import os  # Import os for path checking

        playlist = self.music_playlist.get_playlist(emotion)

        if playlist and len(playlist) > 0:
            # Get the first song from the playlist
            song = playlist[0]
            file_path = song.get('file', '')

            # Check if the file exists
            if os.path.exists(file_path):
                # Play the song
                if self.music_player.play_song(file_path, emotion):
                    print(f"Now playing: {song.get('title', 'Unknown')} for {emotion} mood")
                else:
                    print(f"Failed to play: {file_path}")
            else:
                print(f"Music file not found: {file_path}")
                print(f"Looking for: {os.path.abspath(file_path)}")
        else:
            print(f"No songs in playlist for emotion: {emotion}")

    def update_emotion(self):
        """Update emotion detection and UI"""
        if not self.emotion_detector.is_running:
            return

        try:
            # Get current emotion
            emotion, confidence = self.emotion_detector.get_current_emotion()
            self.current_emotion = emotion

            # Update UI
            self.ui.emotion_page.update_emotion(emotion, confidence)

            # Update playlist
            playlist = self.music_playlist.get_playlist(emotion)
            self.ui.emotion_page.update_playlist(playlist)

            # Update webcam frame
            frame = self.emotion_detector.get_camera_frame()
            if frame is not None:
                self.ui.emotion_page.update_webcam_frame(frame)

            # Automatic music playback based on emotion change
            # Only play music if emotion has changed and confidence is high enough
            if emotion != 'neutral' and confidence > 0.5:
                if emotion != self.last_played_emotion:
                    # Emotion has changed, play appropriate music
                    self.play_emotion_music(emotion)
                    self.last_played_emotion = emotion
            elif emotion == 'neutral' and self.last_played_emotion is not None:
                # Neutral emotion detected, stop music gradually
                print("Neutral emotion detected, fading out music...")
                self.music_player.stop()
                self.last_played_emotion = None

        except Exception as e:
            print(f"Error updating emotion display: {e}")
            # Don't crash the whole app, just skip this update

    def update_visualizations(self):
        """Update all visualizations (called by timer)"""
        if self.is_paused:
            return

        # Get audio chunk from queue
        audio_chunk = self.audio_capture.get_audio_chunk(timeout=0.01)

        if audio_chunk is not None:
            # Process audio
            self.signal_processor.process_audio_chunk(audio_chunk)

        # Get visualization data
        time_data, amplitude_data = self.signal_processor.get_waveform_data()
        peak_amplitude = self.signal_processor.get_peak_amplitude()

        spectrum_freqs, spectrum_mags = self.signal_processor.get_spectrum_data(
            self.min_freq, self.max_freq
        )

        spectrogram_data = self.signal_processor.get_spectrogram_data()
        frequencies, freq_indices = self.signal_processor.get_frequency_axis(
            self.min_freq, self.max_freq, self.is_log_scale
        )

        # Update appropriate page
        if self.current_page == 0:
            # Standard visualizer page
            self.ui.update_waveform(time_data, amplitude_data, peak_amplitude)
            self.ui.update_spectrum(spectrum_freqs, spectrum_mags)

            # Filter spectrogram to frequency range
            if len(freq_indices) > 0 and spectrogram_data.shape[0] > 0:
                spectrogram_filtered = spectrogram_data[freq_indices, :]
                time_extent = spectrogram_data.shape[1]
                self.ui.update_spectrogram(spectrogram_filtered, frequencies, time_extent)

        elif self.current_page == 1:
            # Emotion-based visualizer page
            self.ui.emotion_page.update_waveform(time_data, amplitude_data)
            self.ui.emotion_page.update_spectrum(spectrum_freqs, spectrum_mags)

            # Filter spectrogram to frequency range
            if len(freq_indices) > 0 and spectrogram_data.shape[0] > 0:
                spectrogram_filtered = spectrogram_data[freq_indices, :]
                time_extent = spectrogram_data.shape[1]
                self.ui.emotion_page.update_spectrogram(spectrogram_filtered, frequencies, time_extent)

    def run(self):
        """Run the application"""
        return self.app.exec()

    def cleanup(self):
        """Cleanup resources"""
        self.audio_capture.cleanup()
        if self.emotion_detector.is_running:
            self.emotion_detector.stop()
        if hasattr(self, 'music_player'):
            self.music_player.cleanup()


def main():
    """Main entry point"""
    app = SpectrogramApp()

    try:
        exit_code = app.run()
    except KeyboardInterrupt:
        print("\nShutting down...")
        exit_code = 0
    finally:
        app.cleanup()

    sys.exit(exit_code)


if __name__ == "__main__":
    main()

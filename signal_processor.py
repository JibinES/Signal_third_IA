"""
Signal processing module for STFT computation and spectrogram generation
"""

import numpy as np
from scipy import signal
from scipy.fft import rfft, rfftfreq
from collections import deque
import config


class SignalProcessor:
    """Processes audio data and computes spectrograms"""

    def __init__(self, fft_size: int = config.DEFAULT_FFT_SIZE):
        self.fft_size = fft_size
        self.hop_length = config.HOP_LENGTH
        self.sample_rate = config.SAMPLE_RATE

        # Create window function
        self.window = signal.get_window(config.WINDOW_TYPE, self.fft_size)

        # Calculate frequency bins
        self.frequencies = rfftfreq(self.fft_size, 1.0 / self.sample_rate)

        # Circular buffers for waveform and spectrogram history
        waveform_samples = int(config.WAVEFORM_HISTORY_SECONDS * self.sample_rate)
        self.waveform_buffer = deque(maxlen=waveform_samples)

        # Spectrogram buffer (2D: time x frequency)
        spectrogram_columns = int(
            (config.SPECTROGRAM_HISTORY_SECONDS * self.sample_rate) / self.hop_length
        )
        self.spectrogram_buffer = deque(maxlen=spectrogram_columns)

        # Audio accumulator for FFT processing
        self.audio_accumulator = np.array([], dtype=np.float32)

        # Sensitivity settings
        self.db_min = config.DB_MIN
        self.db_max = config.DB_MAX

    def set_fft_size(self, fft_size: int):
        """Update FFT size"""
        self.fft_size = fft_size
        self.window = signal.get_window(config.WINDOW_TYPE, self.fft_size)
        self.frequencies = rfftfreq(self.fft_size, 1.0 / self.sample_rate)

    def set_sensitivity(self, db_min: float, db_max: float):
        """Update dB range for spectrogram scaling"""
        self.db_min = db_min
        self.db_max = db_max

    def process_audio_chunk(self, audio_data: np.ndarray):
        """Process incoming audio chunk"""
        # Add to waveform buffer
        self.waveform_buffer.extend(audio_data)

        # Add to accumulator for FFT processing
        self.audio_accumulator = np.concatenate([self.audio_accumulator, audio_data])

        # Process complete windows
        while len(self.audio_accumulator) >= self.fft_size:
            # Extract window
            audio_window = self.audio_accumulator[:self.fft_size]

            # Compute FFT
            spectrum = self._compute_fft(audio_window)

            # Add to spectrogram buffer
            self.spectrogram_buffer.append(spectrum)

            # Slide by hop_length
            self.audio_accumulator = self.audio_accumulator[self.hop_length:]

    def _compute_fft(self, audio_window: np.ndarray) -> np.ndarray:
        """Compute FFT and convert to dB scale"""
        # Apply window
        windowed = audio_window * self.window

        # Compute FFT (real FFT for efficiency)
        fft_result = rfft(windowed)

        # Compute magnitude
        magnitude = np.abs(fft_result)

        # Convert to dB scale with safety for log
        with np.errstate(divide='ignore', invalid='ignore'):
            db_spectrum = 20 * np.log10(magnitude + 1e-10)

        # Clip to dB range
        db_spectrum = np.clip(db_spectrum, self.db_min, self.db_max)

        return db_spectrum

    def get_waveform_data(self) -> tuple:
        """Get waveform data for visualization"""
        if len(self.waveform_buffer) == 0:
            return np.array([]), np.array([])

        waveform = np.array(self.waveform_buffer)
        time_axis = np.arange(len(waveform)) / self.sample_rate

        return time_axis, waveform

    def get_spectrogram_data(self) -> np.ndarray:
        """Get spectrogram data as 2D array (frequency x time)"""
        if len(self.spectrogram_buffer) == 0:
            # Return empty array with correct shape
            return np.zeros((len(self.frequencies), 1))

        # Convert deque to 2D array (transpose for proper orientation)
        spectrogram = np.array(self.spectrogram_buffer).T

        # Normalize to 0-1 range for colormap
        spectrogram_normalized = (spectrogram - self.db_min) / (self.db_max - self.db_min)
        spectrogram_normalized = np.clip(spectrogram_normalized, 0, 1)

        return spectrogram_normalized

    def get_frequency_axis(self, min_freq: float, max_freq: float,
                          log_scale: bool = True) -> tuple:
        """Get frequency axis for plotting"""
        # Find indices within frequency range
        freq_mask = (self.frequencies >= min_freq) & (self.frequencies <= max_freq)
        freq_indices = np.where(freq_mask)[0]

        if len(freq_indices) == 0:
            return np.array([]), np.array([0])

        frequencies = self.frequencies[freq_mask]

        return frequencies, freq_indices

    def clear_buffers(self):
        """Clear all buffers"""
        self.waveform_buffer.clear()
        self.spectrogram_buffer.clear()
        self.audio_accumulator = np.array([], dtype=np.float32)

    def get_peak_amplitude(self) -> float:
        """Get current peak amplitude"""
        if len(self.waveform_buffer) == 0:
            return 0.0
        recent_samples = list(self.waveform_buffer)[-config.CHUNK_SIZE:]
        return float(np.max(np.abs(recent_samples)))

    def get_spectrum_data(self, min_freq: float = None, max_freq: float = None) -> tuple:
        """
        Get current frequency spectrum data for visualization
        Returns: (frequencies, magnitudes) tuple
        """
        if len(self.spectrogram_buffer) == 0:
            return np.array([]), np.array([])

        # Get the most recent spectrum (last column)
        current_spectrum = self.spectrogram_buffer[-1]

        # Get all frequencies
        frequencies = self.frequencies
        magnitudes = current_spectrum

        # Filter by frequency range if specified
        if min_freq is not None and max_freq is not None:
            freq_mask = (frequencies >= min_freq) & (frequencies <= max_freq)
            frequencies = frequencies[freq_mask]
            magnitudes = magnitudes[freq_mask]

        return frequencies, magnitudes

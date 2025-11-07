"""
Audio capture module using PyAudio for real-time microphone input
"""

import threading
import queue
import numpy as np
import pyaudio
from typing import Optional, Callable, List
import config


class AudioCapture:
    """Handles real-time audio capture from microphone"""

    def __init__(self):
        self.pa = pyaudio.PyAudio()
        self.stream: Optional[pyaudio.Stream] = None
        self.audio_queue = queue.Queue(maxsize=config.MAX_QUEUE_SIZE)
        self.is_running = False
        self.capture_thread: Optional[threading.Thread] = None
        self.error_callback: Optional[Callable] = None

    def get_device_list(self) -> List[dict]:
        """Get list of available audio input devices"""
        devices = []
        for i in range(self.pa.get_device_count()):
            device_info = self.pa.get_device_info_by_index(i)
            if device_info['maxInputChannels'] > 0:
                devices.append({
                    'index': i,
                    'name': device_info['name'],
                    'sample_rate': int(device_info['defaultSampleRate']),
                    'channels': device_info['maxInputChannels']
                })
        return devices

    def get_default_device_index(self) -> int:
        """Get default input device index"""
        try:
            return self.pa.get_default_input_device_info()['index']
        except Exception:
            return 0

    def start(self, device_index: Optional[int] = None) -> bool:
        """Start audio capture"""
        if self.is_running:
            return False

        try:
            # Use default device if none specified
            if device_index is None:
                device_index = self.get_default_device_index()

            # Open audio stream
            self.stream = self.pa.open(
                format=pyaudio.paInt16,
                channels=config.CHANNELS,
                rate=config.SAMPLE_RATE,
                input=True,
                input_device_index=device_index,
                frames_per_buffer=config.CHUNK_SIZE,
                stream_callback=self._audio_callback
            )

            self.is_running = True
            self.stream.start_stream()
            return True

        except Exception as e:
            if self.error_callback:
                self.error_callback(f"Failed to start audio: {str(e)}")
            return False

    def stop(self):
        """Stop audio capture"""
        if not self.is_running:
            return

        self.is_running = False

        if self.stream:
            self.stream.stop_stream()
            self.stream.close()
            self.stream = None

        # Clear the queue
        while not self.audio_queue.empty():
            try:
                self.audio_queue.get_nowait()
            except queue.Empty:
                break

    def _audio_callback(self, in_data, frame_count, time_info, status):
        """Callback function for PyAudio stream"""
        if status:
            print(f"Audio status: {status}")

        # Convert bytes to numpy array
        audio_data = np.frombuffer(in_data, dtype=np.int16)

        # Normalize to [-1.0, 1.0]
        audio_data = audio_data.astype(np.float32) / 32768.0

        # Add to queue (non-blocking)
        try:
            self.audio_queue.put_nowait(audio_data)
        except queue.Full:
            # Drop oldest data if queue is full
            try:
                self.audio_queue.get_nowait()
                self.audio_queue.put_nowait(audio_data)
            except (queue.Empty, queue.Full):
                pass

        return (in_data, pyaudio.paContinue)

    def get_audio_chunk(self, timeout: float = 0.1) -> Optional[np.ndarray]:
        """Get next audio chunk from queue"""
        try:
            return self.audio_queue.get(timeout=timeout)
        except queue.Empty:
            return None

    def set_error_callback(self, callback: Callable):
        """Set callback for error messages"""
        self.error_callback = callback

    def cleanup(self):
        """Clean up resources"""
        self.stop()
        self.pa.terminate()

    def __del__(self):
        """Destructor"""
        self.cleanup()

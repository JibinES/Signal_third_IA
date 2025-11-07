"""
Music player module for automatic emotion-based playback
Uses pygame for cross-platform audio playback
"""

import os
import pygame
from threading import Thread, Lock
import time

class MusicPlayer:
    """Handles automatic music playback based on emotion"""

    def __init__(self):
        """Initialize the music player"""
        # Initialize pygame mixer for audio playback
        pygame.mixer.init(frequency=44100, size=-16, channels=2, buffer=512)

        self.current_song = None
        self.current_emotion = None
        self.is_playing = False
        self.volume = 0.7  # Default volume (0.0 to 1.0)
        self.lock = Lock()
        self.fade_duration = 2000  # Fade duration in milliseconds

        # Set initial volume
        pygame.mixer.music.set_volume(self.volume)

        print("Music player initialized")

    def play_song(self, file_path, emotion):
        """Play a song file with fade-in effect"""
        with self.lock:
            try:
                # Check if file exists
                if not os.path.exists(file_path):
                    print(f"Music file not found: {file_path}")
                    return False

                # If a song is playing and it's different, fade out first
                if self.is_playing and self.current_song != file_path:
                    print(f"Fading out current song...")
                    pygame.mixer.music.fadeout(self.fade_duration)
                    time.sleep(self.fade_duration / 1000)  # Wait for fade out

                # Load and play the new song
                print(f"Playing: {os.path.basename(file_path)} for {emotion} mood")
                pygame.mixer.music.load(file_path)
                pygame.mixer.music.play(-1, fade_ms=self.fade_duration)  # -1 for loop, fade in

                self.current_song = file_path
                self.current_emotion = emotion
                self.is_playing = True

                return True

            except pygame.error as e:
                print(f"Error playing music: {e}")
                return False
            except Exception as e:
                print(f"Unexpected error playing music: {e}")
                return False

    def stop(self):
        """Stop playing music with fade-out"""
        with self.lock:
            if self.is_playing:
                print("Stopping music...")
                pygame.mixer.music.fadeout(self.fade_duration)
                self.is_playing = False
                self.current_song = None
                self.current_emotion = None

    def pause(self):
        """Pause the current song"""
        if self.is_playing:
            pygame.mixer.music.pause()
            print("Music paused")

    def resume(self):
        """Resume the paused song"""
        if self.is_playing:
            pygame.mixer.music.unpause()
            print("Music resumed")

    def set_volume(self, volume):
        """Set playback volume (0.0 to 1.0)"""
        self.volume = max(0.0, min(1.0, volume))
        pygame.mixer.music.set_volume(self.volume)
        print(f"Volume set to {int(self.volume * 100)}%")

    def is_playing_for_emotion(self, emotion):
        """Check if music is already playing for this emotion"""
        return self.is_playing and self.current_emotion == emotion

    def cleanup(self):
        """Clean up the music player"""
        self.stop()
        pygame.mixer.quit()
        print("Music player cleaned up")
"""
Music playlist management for emotion-based music player
"""

import json
import os
from typing import Dict, List


class MusicPlaylist:
    """Manages emotion-based music playlists"""

    def __init__(self, playlist_file='playlists.json'):
        self.playlist_file = playlist_file
        self.playlists = {
            'happy': [],
            'sad': [],
            'angry': []
        }
        self.current_emotion = None
        self.load_playlists()

    def load_playlists(self):
        """Load playlists from JSON file"""
        if os.path.exists(self.playlist_file):
            try:
                with open(self.playlist_file, 'r') as f:
                    self.playlists = json.load(f)
                print(f"Loaded playlists from {self.playlist_file}")
            except Exception as e:
                print(f"Error loading playlists: {e}")
                self._create_default_playlists()
        else:
            self._create_default_playlists()

    def _create_default_playlists(self):
        """Create default playlists"""
        self.playlists = {
            'happy': [
                {'title': 'Happy - Pharrell Williams', 'file': 'happy_song1.mp3'},
                {'title': 'Walking on Sunshine - Katrina and the Waves', 'file': 'happy_song2.mp3'},
                {'title': 'Good Vibrations - The Beach Boys', 'file': 'happy_song3.mp3'},
                {'title': 'Don\'t Stop Me Now - Queen', 'file': 'happy_song4.mp3'},
                {'title': 'Uptown Funk - Bruno Mars', 'file': 'happy_song5.mp3'}
            ],
            'sad': [
                {'title': 'Someone Like You - Adele', 'file': 'sad_song1.mp3'},
                {'title': 'The Scientist - Coldplay', 'file': 'sad_song2.mp3'},
                {'title': 'Yesterday - The Beatles', 'file': 'sad_song3.mp3'},
                {'title': 'Hurt - Johnny Cash', 'file': 'sad_song4.mp3'},
                {'title': 'Tears in Heaven - Eric Clapton', 'file': 'sad_song5.mp3'}
            ],
            'angry': [
                {'title': 'Break Stuff - Limp Bizkit', 'file': 'angry_song1.mp3'},
                {'title': 'Killing in the Name - Rage Against the Machine', 'file': 'angry_song2.mp3'},
                {'title': 'Bodies - Drowning Pool', 'file': 'angry_song3.mp3'},
                {'title': 'Lose Yourself - Eminem', 'file': 'angry_song4.mp3'},
                {'title': 'Enter Sandman - Metallica', 'file': 'angry_song5.mp3'}
            ]
        }
        self.save_playlists()

    def save_playlists(self):
        """Save playlists to JSON file"""
        try:
            with open(self.playlist_file, 'w') as f:
                json.dump(self.playlists, f, indent=2)
            print(f"Saved playlists to {self.playlist_file}")
        except Exception as e:
            print(f"Error saving playlists: {e}")

    def get_playlist(self, emotion: str) -> List[Dict]:
        """Get playlist for specific emotion"""
        emotion = emotion.lower()
        return self.playlists.get(emotion, [])

    def add_song(self, emotion: str, title: str, file: str):
        """Add a song to an emotion playlist"""
        emotion = emotion.lower()
        if emotion in self.playlists:
            self.playlists[emotion].append({'title': title, 'file': file})
            self.save_playlists()
            return True
        return False

    def remove_song(self, emotion: str, index: int):
        """Remove a song from a playlist"""
        emotion = emotion.lower()
        if emotion in self.playlists and 0 <= index < len(self.playlists[emotion]):
            self.playlists[emotion].pop(index)
            self.save_playlists()
            return True
        return False

    def get_playlist_summary(self) -> Dict:
        """Get summary of all playlists"""
        summary = {}
        for emotion, songs in self.playlists.items():
            summary[emotion] = {
                'count': len(songs),
                'songs': [song['title'] for song in songs]
            }
        return summary

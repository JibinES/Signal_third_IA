"""
Download pre-trained emotion detection model
This script downloads a lightweight CNN model trained on FER2013 dataset
"""

import os
import urllib.request
import sys

MODEL_URL = "https://github.com/atulapra/Emotion-detection/raw/master/model.h5"
MODEL_PATH = "emotion_model.h5"

def download_model():
    """Download the pre-trained emotion detection model"""

    if os.path.exists(MODEL_PATH):
        print(f"✅ Model already exists at: {MODEL_PATH}")
        return True

    print(f"📥 Downloading emotion detection model...")
    print(f"   URL: {MODEL_URL}")
    print(f"   This may take a few minutes...")

    try:
        def progress_hook(count, block_size, total_size):
            percent = int(count * block_size * 100 / total_size)
            sys.stdout.write(f"\r   Progress: {percent}%")
            sys.stdout.flush()

        urllib.request.urlretrieve(MODEL_URL, MODEL_PATH, progress_hook)
        print(f"\n✅ Model downloaded successfully!")
        print(f"   Saved to: {MODEL_PATH}")
        return True

    except Exception as e:
        print(f"\n❌ Error downloading model: {e}")
        print("\n📝 Manual download instructions:")
        print(f"   1. Visit: {MODEL_URL}")
        print(f"   2. Download the file")
        print(f"   3. Save it as '{MODEL_PATH}' in this directory")
        return False

if __name__ == "__main__":
    print("=" * 60)
    print("   Emotion Detection Model Downloader")
    print("=" * 60)
    print()

    success = download_model()

    print()
    if success:
        print("🎉 Setup complete! You can now run the emotion detector.")
        print("   The model detects 7 emotions:")
        print("   - Angry, Disgust, Fear, Happy, Sad, Surprise, Neutral")
    else:
        print("⚠️  Please download the model manually to continue.")
    print()

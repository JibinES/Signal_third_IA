#!/bin/bash
# Setup script for Real-Time Audio Spectrogram Visualizer

echo "=== Audio Spectrogram Visualizer Setup ==="
echo ""

# Check if we're on macOS
if [[ "$OSTYPE" != "darwin"* ]]; then
    echo "⚠️  Warning: This application is designed for macOS"
    echo ""
fi

# Check if brew is installed
if ! command -v brew &> /dev/null; then
    echo "❌ Homebrew not found. Please install Homebrew first:"
    echo "   /bin/bash -c \"\$(curl -fsSL https://raw.githubusercontent.com/Homebrew/install/HEAD/install.sh)\""
    exit 1
fi

# Check if PortAudio is installed
echo "Checking for PortAudio..."
if brew list portaudio &> /dev/null; then
    echo "✅ PortAudio is already installed"
else
    echo "Installing PortAudio..."
    brew install portaudio
    if [ $? -eq 0 ]; then
        echo "✅ PortAudio installed successfully"
    else
        echo "❌ Failed to install PortAudio"
        exit 1
    fi
fi

# Check if Python 3 is installed
if ! command -v python3 &> /dev/null; then
    echo "❌ Python 3 not found. Please install Python 3.8 or later"
    exit 1
fi

echo "✅ Python 3 found: $(python3 --version)"
echo ""

# Create virtual environment if it doesn't exist
if [ ! -d "venv" ]; then
    echo "Creating virtual environment..."
    python3 -m venv venv
    if [ $? -eq 0 ]; then
        echo "✅ Virtual environment created"
    else
        echo "❌ Failed to create virtual environment"
        exit 1
    fi
else
    echo "✅ Virtual environment already exists"
fi

# Activate virtual environment
echo ""
echo "Activating virtual environment..."
source venv/bin/activate

# Install Python dependencies
echo ""
echo "Installing Python dependencies..."
pip install --upgrade pip
pip install -r requirements.txt

if [ $? -eq 0 ]; then
    echo ""
    echo "✅ All dependencies installed successfully!"
    echo ""
    echo "=== Setup Complete ==="
    echo ""
    echo "To run the application:"
    echo "  1. Activate the virtual environment: source venv/bin/activate"
    echo "  2. Run the application: python main.py"
    echo ""
    echo "Note: macOS will prompt for microphone permissions on first run."
else
    echo "❌ Failed to install Python dependencies"
    exit 1
fi

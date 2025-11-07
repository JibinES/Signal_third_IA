"""
PyQt Compatibility Layer
Allows the application to work with either PyQt5 or PyQt6
"""

import sys

# Try to import PyQt6 first, fall back to PyQt5
try:
    from PyQt6.QtWidgets import *
    from PyQt6.QtCore import *
    from PyQt6.QtGui import *
    print("Using PyQt6")
    PYQT_VERSION = 6
except ImportError:
    try:
        from PyQt5.QtWidgets import *
        from PyQt5.QtCore import *
        from PyQt5.QtGui import *
        print("Using PyQt5")
        PYQT_VERSION = 5
    except ImportError:
        print("Error: Neither PyQt6 nor PyQt5 is available!")
        print("Please install PyQt5 using:")
        print("  sudo apt-get install python3-pyqt5")
        sys.exit(1)

# Export version for other modules to use if needed
__all__ = ['PYQT_VERSION']
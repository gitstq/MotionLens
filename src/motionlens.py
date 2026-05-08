"""
MotionLens - Lightweight AI Motion Capture & Analysis Engine

A zero-heavy-dependency Python library for real-time human pose estimation,
skeleton tracking, gesture recognition, facial landmark detection, and
motion data export.
"""

__version__ = "1.0.0"
__author__ = "MotionLens Team"

from .cli import main

__all__ = ["main", "__version__"]

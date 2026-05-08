"""
Utility modules for MotionLens.
"""

import math
import numpy as np
from typing import List, Tuple, Dict, Optional


def calculate_angle(a: Tuple, b: Tuple, c: Tuple) -> float:
    """
    Calculate angle at point b given three points a, b, c.

    Args:
        a: Point (x, y)
        b: Vertex point (x, y)
        c: Point (x, y)

    Returns:
        Angle in degrees
    """
    a = np.array(a)
    b = np.array(b)
    c = np.array(c)

    radians = np.arctan2(c[1] - b[1], c[0] - b[0]) - np.arctan2(a[1] - b[1], a[0] - b[0])
    angle = np.abs(radians * 180.0 / np.pi)

    if angle > 180.0:
        angle = 360 - angle

    return float(angle)


def calculate_distance(a: Tuple, b: Tuple) -> float:
    """Calculate Euclidean distance between two points."""
    return float(math.sqrt((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2))


def normalize_landmarks(landmarks: List[Dict], width: int, height: int) -> List[Dict]:
    """Normalize landmark coordinates to pixel space."""
    return [
        {
            "x": lm["x"] * width,
            "y": lm["y"] * height,
            "z": lm["z"] * max(width, height),
            "visibility": lm.get("visibility", 1.0),
        }
        for lm in landmarks
    ]


def smooth_landmarks(landmarks_history: List[List[Dict]], alpha: float = 0.3) -> List[Dict]:
    """
    Apply exponential moving average smoothing to landmarks.

    Args:
        landmarks_history: List of landmark frames (newest last)
        alpha: Smoothing factor (0=smooth, 1=no smoothing)

    Returns:
        Smoothed landmarks
    """
    if len(landmarks_history) < 2:
        return landmarks_history[-1] if landmarks_history else []

    smoothed = []
    current = landmarks_history[-1]
    previous = landmarks_history[-2]

    for curr_lm, prev_lm in zip(current, previous):
        smoothed.append({
            "x": alpha * curr_lm["x"] + (1 - alpha) * prev_lm["x"],
            "y": alpha * curr_lm["y"] + (1 - alpha) * prev_lm["y"],
            "z": alpha * curr_lm["z"] + (1 - alpha) * prev_lm["z"],
            "visibility": curr_lm.get("visibility", 1.0),
        })

    return smoothed


def get_body_angles(landmarks: List[Dict]) -> Dict[str, float]:
    """
    Calculate key body joint angles from pose landmarks.

    Returns dict with angles for: left_elbow, right_elbow, left_knee, right_knee,
    left_shoulder, right_shoulder, left_hip, right_hip
    """
    angles = {}

    def get_point(idx):
        if idx < len(landmarks):
            lm = landmarks[idx]
            return (lm["x"], lm["y"])
        return (0, 0)

    # Left elbow angle (shoulder-elbow-wrist)
    angles["left_elbow"] = calculate_angle(
        get_point(11), get_point(13), get_point(15)
    )
    # Right elbow angle
    angles["right_elbow"] = calculate_angle(
        get_point(12), get_point(14), get_point(16)
    )
    # Left knee angle (hip-knee-ankle)
    angles["left_knee"] = calculate_angle(
        get_point(23), get_point(25), get_point(27)
    )
    # Right knee angle
    angles["right_knee"] = calculate_angle(
        get_point(24), get_point(26), get_point(28)
    )
    # Left shoulder angle
    angles["left_shoulder"] = calculate_angle(
        get_point(13), get_point(11), get_point(23)
    )
    # Right shoulder angle
    angles["right_shoulder"] = calculate_angle(
        get_point(14), get_point(12), get_point(24)
    )
    # Left hip angle
    angles["left_hip"] = calculate_angle(
        get_point(11), get_point(23), get_point(25)
    )
    # Right hip angle
    angles["right_hip"] = calculate_angle(
        get_point(12), get_point(24), get_point(26)
    )

    return angles


def estimate_speed(
    landmarks_prev: List[Dict],
    landmarks_curr: List[Dict],
    dt: float,
    joint_indices: List[int] = None,
) -> Dict[str, float]:
    """
    Estimate joint movement speed between two frames.

    Args:
        landmarks_prev: Previous frame landmarks
        landmarks_curr: Current frame landmarks
        dt: Time delta in seconds
        joint_indices: Joint indices to measure (default: major joints)

    Returns:
        Dict mapping joint names to speed values
    """
    if joint_indices is None:
        joint_indices = [0, 11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28]

    joint_names = [
        "nose", "left_shoulder", "right_shoulder",
        "left_elbow", "right_elbow", "left_wrist", "right_wrist",
        "left_hip", "right_hip", "left_knee", "right_knee",
        "left_ankle", "right_ankle"
    ]

    speeds = {}
    for i, idx in enumerate(joint_indices):
        if idx < len(landmarks_prev) and idx < len(landmarks_curr):
            prev_pt = (landmarks_prev[idx]["x"], landmarks_prev[idx]["y"])
            curr_pt = (landmarks_curr[idx]["x"], landmarks_curr[idx]["y"])
            dist = calculate_distance(prev_pt, curr_pt)
            speed = dist / dt if dt > 0 else 0
            name = joint_names[i] if i < len(joint_names) else f"joint_{idx}"
            speeds[name] = float(speed)

    return speeds

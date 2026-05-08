"""
Pose Detector Module - Core pose estimation engine using MediaPipe.
"""

import cv2
import numpy as np
from typing import List, Dict, Optional, Tuple, Any
from dataclasses import dataclass, field, asdict
import time
import json

# MediaPipe Pose landmark connections for skeleton drawing
try:
    import mediapipe as mp
    POSE_CONNECTIONS = mp.solutions.pose.POSE_CONNECTIONS
except (ImportError, AttributeError):
    POSE_CONNECTIONS = []

# Standard skeleton joint names (33 landmarks)
JOINT_NAMES = [
    "nose", "left_eye_inner", "left_eye", "left_eye_outer",
    "right_eye_inner", "right_eye", "right_eye_outer",
    "left_ear", "right_ear", "mouth_left", "mouth_right",
    "left_shoulder", "right_shoulder", "left_elbow", "right_elbow",
    "left_wrist", "right_wrist", "left_pinky", "right_pinky",
    "left_index", "right_index", "left_thumb", "right_thumb",
    "left_hip", "right_hip", "left_knee", "right_knee",
    "left_ankle", "right_ankle", "left_heel", "right_heel",
    "left_foot_index", "right_foot_index"
]

# Key joint indices for BVH export
BVH_ROOT_JOINTS = {
    "hips": 23,
    "spine": 24,
    "chest": 12,
    "neck": 0,
    "head": 0,
    "left_shoulder": 11,
    "right_shoulder": 12,
    "left_elbow": 13,
    "right_elbow": 14,
    "left_wrist": 15,
    "right_wrist": 16,
    "left_hip": 23,
    "right_hip": 24,
    "left_knee": 25,
    "right_knee": 26,
    "left_ankle": 27,
    "right_ankle": 28,
}

# Skeleton bone connections for drawing
SKELETON_BONES = [
    (11, 12),  # shoulders
    (11, 13),  # left upper arm
    (13, 15),  # left forearm
    (12, 14),  # right upper arm
    (14, 16),  # right forearm
    (11, 23),  # left torso
    (12, 24),  # right torso
    (23, 24),  # hips
    (23, 25),  # left thigh
    (25, 27),  # left shin
    (27, 29),  # left foot
    (27, 31),  # left toes
    (24, 26),  # right thigh
    (26, 28),  # right shin
    (28, 30),  # right foot
    (28, 32),  # right toes
    (15, 17),  # left hand
    (15, 19),  # left hand
    (15, 21),  # left hand
    (16, 18),  # right hand
    (16, 20),  # right hand
    (16, 22),  # right hand
]


@dataclass
class PoseLandmark:
    """Single pose landmark data."""
    x: float = 0.0
    y: float = 0.0
    z: float = 0.0
    visibility: float = 0.0
    name: str = ""


@dataclass
class PoseResult:
    """Complete pose detection result for one person."""
    person_id: int = 0
    landmarks: List[PoseLandmark] = field(default_factory=list)
    landmarks_raw: List[Dict] = field(default_factory=list)
    bbox: Optional[Dict] = None
    confidence: float = 0.0
    timestamp: float = 0.0

    def to_dict(self) -> Dict:
        """Convert to dictionary."""
        return {
            "person_id": self.person_id,
            "confidence": self.confidence,
            "timestamp": self.timestamp,
            "bbox": self.bbox,
            "landmarks": [
                {"name": lm.name, "x": lm.x, "y": lm.y, "z": lm.z, "visibility": lm.visibility}
                for lm in self.landmarks
            ]
        }

    def get_joint(self, name: str) -> Optional[PoseLandmark]:
        """Get a specific joint by name."""
        for lm in self.landmarks:
            if lm.name == name:
                return lm
        return None

    def get_joint_position(self, name: str) -> Optional[Tuple[float, float, float]]:
        """Get joint 3D position (x, y, z)."""
        joint = self.get_joint(name)
        if joint:
            return (joint.x, joint.y, joint.z)
        return None


@dataclass
class FrameResult:
    """Detection results for a single frame."""
    frame_index: int = 0
    timestamp: float = 0.0
    fps: float = 0.0
    poses: List[PoseResult] = field(default_factory=list)
    image_width: int = 0
    image_height: int = 0

    def to_dict(self) -> Dict:
        """Convert to dictionary."""
        return {
            "frame_index": self.frame_index,
            "timestamp": self.timestamp,
            "fps": self.fps,
            "image_size": {"width": self.image_width, "height": self.image_height},
            "num_persons": len(self.poses),
            "poses": [p.to_dict() for p in self.poses]
        }


class PoseDetector:
    """
    Core pose estimation engine using MediaPipe Pose.

    Supports real-time multi-person pose detection with configurable
    model complexity and detection parameters.
    """

    MODEL_MAP = {
        "pose_landmark_lite": 0,
        "pose_landmark_full": 1,
        "pose_landmark_heavy": 2,
    }

    def __init__(
        self,
        model_complexity: int = 2,
        min_detection_confidence: float = 0.5,
        min_tracking_confidence: float = 0.5,
        static_image_mode: bool = False,
        smooth_landmarks: bool = True,
        enable_segmentation: bool = False,
        max_persons: int = 3,
    ):
        """
        Initialize pose detector.

        Args:
            model_complexity: 0=lite, 1=full, 2=heavy
            min_detection_confidence: Min confidence for detection (0.0-1.0)
            min_tracking_confidence: Min confidence for tracking (0.0-1.0)
            static_image_mode: If True, treats input as independent images
            smooth_landmarks: If True, applies filtering to reduce jitter
            enable_segmentation: If True, outputs segmentation mask
            max_persons: Maximum number of persons to detect
        """
        self.model_complexity = model_complexity
        self.min_detection_confidence = min_detection_confidence
        self.min_tracking_confidence = min_tracking_confidence
        self.static_image_mode = static_image_mode
        self.smooth_landmarks = smooth_landmarks
        self.enable_segmentation = enable_segmentation
        self.max_persons = max_persons

        self._mp_pose = mp.solutions.pose
        self._pose = None
        self._frame_count = 0
        self._start_time = time.time()

        self._initialize()

    def _initialize(self):
        """Initialize MediaPipe Pose solution."""
        self._pose = self._mp_pose.Pose(
            static_image_mode=self.static_image_mode,
            model_complexity=self.model_complexity,
            smooth_landmarks=self.smooth_landmarks,
            enable_segmentation=self.enable_segmentation,
            min_detection_confidence=self.min_detection_confidence,
            min_tracking_confidence=self.min_tracking_confidence,
        )

    def detect(self, image: np.ndarray, timestamp: float = None) -> FrameResult:
        """
        Detect poses in an image frame.

        Args:
            image: Input image (BGR format, numpy array)
            timestamp: Optional timestamp in seconds

        Returns:
            FrameResult with detected poses
        """
        if timestamp is None:
            timestamp = time.time() - self._start_time

        h, w = image.shape[:2]
        rgb_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        results = self._pose.process(rgb_image)

        frame_result = FrameResult(
            frame_index=self._frame_count,
            timestamp=timestamp,
            fps=self.get_fps(),
            image_width=w,
            image_height=h,
        )

        if results.pose_landmarks:
            pose_result = self._build_pose_result(
                results.pose_landmarks, w, h, timestamp
            )
            frame_result.poses.append(pose_result)

        self._frame_count += 1
        return frame_result

    def detect_multi(self, image: np.ndarray, timestamp: float = None) -> FrameResult:
        """
        Detect multiple persons using holistic approach.

        Args:
            image: Input image (BGR format)
            timestamp: Optional timestamp

        Returns:
            FrameResult with multiple detected poses
        """
        if timestamp is None:
            timestamp = time.time() - self._start_time

        h, w = image.shape[:2]
        rgb_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        results = self._pose.process(rgb_image)

        frame_result = FrameResult(
            frame_index=self._frame_count,
            timestamp=timestamp,
            fps=self.get_fps(),
            image_width=w,
            image_height=h,
        )

        if results.pose_landmarks:
            pose_result = self._build_pose_result(
                results.pose_landmarks, w, h, timestamp
            )
            frame_result.poses.append(pose_result)

        self._frame_count += 1
        return frame_result

    def _build_pose_result(
        self, landmarks, width: int, height: int, timestamp: float
    ) -> PoseResult:
        """Build PoseResult from MediaPipe landmarks."""
        pose = PoseResult(timestamp=timestamp)

        # Calculate average visibility as confidence
        visibilities = [lm.visibility for lm in landmarks.landmark]
        pose.confidence = float(np.mean(visibilities))

        # Build landmarks list
        for i, lm in enumerate(landmarks.landmark):
            name = JOINT_NAMES[i] if i < len(JOINT_NAMES) else f"joint_{i}"
            pose_landmark = PoseLandmark(
                x=float(lm.x),
                y=float(lm.y),
                z=float(lm.z),
                visibility=float(lm.visibility),
                name=name,
            )
            pose.landmarks.append(pose_landmark)
            pose.landmarks_raw.append({
                "x": float(lm.x),
                "y": float(lm.y),
                "z": float(lm.z),
                "visibility": float(lm.visibility),
            })

        # Calculate bounding box
        xs = [lm.x for lm in landmarks.landmark if lm.visibility > 0.5]
        ys = [lm.y for lm in landmarks.landmark if lm.visibility > 0.5]
        if xs and ys:
            pose.bbox = {
                "x_min": int(min(xs) * width),
                "y_min": int(min(ys) * height),
                "x_max": int(max(xs) * width),
                "y_max": int(max(ys) * height),
                "width": int((max(xs) - min(xs)) * width),
                "height": int((max(ys) - min(ys)) * height),
            }

        return pose

    def get_fps(self) -> float:
        """Get current detection FPS."""
        elapsed = time.time() - self._start_time
        if elapsed > 0:
            return self._frame_count / elapsed
        return 0.0

    def reset(self):
        """Reset frame counter and timer."""
        self._frame_count = 0
        self._start_time = time.time()

    def release(self):
        """Release resources."""
        if self._pose:
            self._pose.close()
            self._pose = None

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.release()

    def __del__(self):
        self.release()


class SkeletonDrawer:
    """Utility class for drawing skeleton overlays on images."""

    # Color palette for different persons
    PERSON_COLORS = [
        (0, 255, 0),    # Green
        (255, 0, 0),    # Blue
        (0, 0, 255),    # Red
        (255, 255, 0),  # Cyan
        (255, 0, 255),  # Magenta
        (0, 255, 255),  # Yellow
    ]

    JOINT_COLOR = (0, 255, 128)
    BONE_COLOR = (255, 200, 0)
    BBOX_COLOR = (0, 200, 255)
    TEXT_COLOR = (255, 255, 255)

    def __init__(
        self,
        joint_radius: int = 5,
        bone_thickness: int = 3,
        show_joints: bool = True,
        show_bones: bool = True,
        show_labels: bool = False,
    ):
        self.joint_radius = joint_radius
        self.bone_thickness = bone_thickness
        self.show_joints = show_joints
        self.show_bones = show_bones
        self.show_labels = show_labels

    def draw(self, image: np.ndarray, frame_result: FrameResult) -> np.ndarray:
        """
        Draw skeleton overlay on image.

        Args:
            image: Input image (BGR)
            frame_result: FrameResult from PoseDetector

        Returns:
            Annotated image
        """
        output = image.copy()

        for i, pose in enumerate(frame_result.poses):
            color = self.PERSON_COLORS[i % len(self.PERSON_COLORS)]
            output = self._draw_pose(output, pose, color)

        return output

    def _draw_pose(self, image: np.ndarray, pose: PoseResult, color: Tuple) -> np.ndarray:
        """Draw a single pose skeleton."""
        h, w = image.shape[:2]

        if self.show_bones:
            for start_idx, end_idx in SKELETON_BONES:
                if start_idx < len(pose.landmarks) and end_idx < len(pose.landmarks):
                    start = pose.landmarks[start_idx]
                    end = pose.landmarks[end_idx]
                    if start.visibility > 0.5 and end.visibility > 0.5:
                        pt1 = (int(start.x * w), int(start.y * h))
                        pt2 = (int(end.x * w), int(end.y * h))
                        cv2.line(image, pt1, pt2, color, self.bone_thickness,
                                 cv2.LINE_AA)

        if self.show_joints:
            for lm in pose.landmarks:
                if lm.visibility > 0.5:
                    pt = (int(lm.x * w), int(lm.y * h))
                    cv2.circle(image, pt, self.joint_radius, self.JOINT_COLOR, -1,
                               cv2.LINE_AA)
                    if self.show_labels:
                        cv2.putText(image, lm.name, pt,
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.3,
                                    self.TEXT_COLOR, 1, cv2.LINE_AA)

        # Draw bounding box
        if pose.bbox:
            bbox = pose.bbox
            cv2.rectangle(image,
                          (bbox["x_min"], bbox["y_min"]),
                          (bbox["x_max"], bbox["y_max"]),
                          self.BBOX_COLOR, 2, cv2.LINE_AA)

        return image

    @staticmethod
    def draw_fps(image: np.ndarray, fps: float) -> np.ndarray:
        """Draw FPS counter on image."""
        text = f"FPS: {fps:.1f}"
        cv2.putText(image, text, (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2,
                    cv2.LINE_AA)
        return image

    @staticmethod
    def draw_info(image: np.ndarray, info: Dict) -> np.ndarray:
        """Draw info overlay on image."""
        y_offset = 60
        for key, value in info.items():
            text = f"{key}: {value}"
            cv2.putText(image, text, (10, y_offset),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1,
                        cv2.LINE_AA)
            y_offset += 25
        return image

"""
Hand Detector Module - Hand landmark detection and gesture recognition.
"""

import cv2
import mediapipe as mp
import numpy as np
from typing import List, Dict, Optional, Tuple
from dataclasses import dataclass, field
import time


# MediaPipe Hand landmark connections
HAND_CONNECTIONS = mp.solutions.hands.HAND_CONNECTIONS

# Hand landmark names (21 landmarks)
HAND_JOINT_NAMES = [
    "wrist",
    "thumb_cmc", "thumb_mcp", "thumb_ip", "thumb_tip",
    "index_mcp", "index_pip", "index_dip", "index_tip",
    "middle_mcp", "middle_pip", "middle_dip", "middle_tip",
    "ring_mcp", "ring_pip", "ring_dip", "ring_tip",
    "pinky_mcp", "pinky_pip", "pinky_dip", "pinky_tip",
]

# Finger tip and pip indices for gesture recognition
FINGER_TIPS = [4, 8, 12, 16, 20]  # thumb, index, middle, ring, pinky
FINGER_PIPS = [3, 6, 10, 14, 18]
FINGER_MCPS = [2, 5, 9, 13, 17]


@dataclass
class HandLandmark:
    """Single hand landmark."""
    x: float = 0.0
    y: float = 0.0
    z: float = 0.0
    name: str = ""


@dataclass
class HandResult:
    """Hand detection result."""
    hand_id: int = 0
    handedness: str = "Unknown"  # "Left" or "Right"
    landmarks: List[HandLandmark] = field(default_factory=list)
    gesture: str = "Unknown"
    confidence: float = 0.0
    timestamp: float = 0.0
    bbox: Optional[Dict] = None

    def to_dict(self) -> Dict:
        return {
            "hand_id": self.hand_id,
            "handedness": self.handedness,
            "gesture": self.gesture,
            "confidence": self.confidence,
            "timestamp": self.timestamp,
            "bbox": self.bbox,
            "landmarks": [
                {"name": lm.name, "x": lm.x, "y": lm.y, "z": lm.z}
                for lm in self.landmarks
            ]
        }


# Gesture definitions
GESTURES = {
    "fist": "Fist",
    "open_palm": "Open Palm",
    "thumbs_up": "Thumbs Up",
    "thumbs_down": "Thumbs Down",
    "peace": "Peace / Victory",
    "pointing": "Pointing",
    "ok": "OK Sign",
    "rock": "Rock",
    "call": "Call Me",
    "unknown": "Unknown",
}


class HandDetector:
    """
    Hand landmark detection and gesture recognition engine.

    Detects hand landmarks, classifies handedness, and recognizes
    common hand gestures in real-time.
    """

    def __init__(
        self,
        max_num_hands: int = 2,
        min_detection_confidence: float = 0.7,
        min_tracking_confidence: float = 0.5,
        static_image_mode: bool = False,
    ):
        self.max_num_hands = max_num_hands
        self.min_detection_confidence = min_detection_confidence
        self.min_tracking_confidence = min_tracking_confidence
        self.static_image_mode = static_image_mode

        self._mp_hands = mp.solutions.hands
        self._hands = None
        self._frame_count = 0
        self._start_time = time.time()
        self._initialize()

    def _initialize(self):
        self._hands = self._mp_hands.Hands(
            static_image_mode=self.static_image_mode,
            max_num_hands=self.max_num_hands,
            min_detection_confidence=self.min_detection_confidence,
            min_tracking_confidence=self.min_tracking_confidence,
        )

    def detect(self, image: np.ndarray, timestamp: float = None) -> List[HandResult]:
        """Detect hands in an image."""
        if timestamp is None:
            timestamp = time.time() - self._start_time

        h, w = image.shape[:2]
        rgb_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        results = self._hands.process(rgb_image)

        hand_results = []

        if results.multi_hand_landmarks and results.multi_handedness:
            for idx, (hand_landmarks, handedness) in enumerate(
                zip(results.multi_hand_landmarks, results.multi_handedness)
            ):
                hand_result = self._build_hand_result(
                    hand_landmarks, handedness, w, h, idx, timestamp
                )
                hand_result.gesture = self._recognize_gesture(hand_result)
                hand_results.append(hand_result)

        self._frame_count += 1
        return hand_results

    def _build_hand_result(
        self, landmarks, handedness, width: int, height: int,
        hand_id: int, timestamp: float
    ) -> HandResult:
        """Build HandResult from MediaPipe landmarks."""
        result = HandResult(hand_id=hand_id, timestamp=timestamp)

        # Handedness
        label = handedness.classification[0].label
        score = handedness.classification[0].score
        result.handedness = label
        result.confidence = float(score)

        # Landmarks
        for i, lm in enumerate(landmarks.landmark):
            name = HAND_JOINT_NAMES[i] if i < len(HAND_JOINT_NAMES) else f"joint_{i}"
            result.landmarks.append(HandLandmark(
                x=float(lm.x), y=float(lm.y), z=float(lm.z), name=name
            ))

        # Bounding box
        xs = [lm.x for lm in landmarks.landmark]
        ys = [lm.y for lm in landmarks.landmark]
        result.bbox = {
            "x_min": int(min(xs) * width),
            "y_min": int(min(ys) * height),
            "x_max": int(max(xs) * width),
            "y_max": int(max(ys) * height),
        }

        return result

    def _recognize_gesture(self, hand: HandResult) -> str:
        """Recognize hand gesture from landmarks."""
        if len(hand.landmarks) < 21:
            return GESTURES["unknown"]

        lms = hand.landmarks

        # Check if fingers are extended
        fingers_extended = []

        # Thumb (special case - check x direction based on handedness)
        if hand.handedness == "Right":
            fingers_extended.append(lms[4].x < lms[3].x)
        else:
            fingers_extended.append(lms[4].x > lms[3].x)

        # Other fingers (tip above PIP)
        for tip_idx, pip_idx in zip(FINGER_TIPS[1:], FINGER_PIPS[1:]):
            fingers_extended.append(lms[tip_idx].y < lms[pip_idx].y)

        # Classify gesture
        extended_count = sum(fingers_extended)

        if extended_count == 0:
            return GESTURES["fist"]
        elif extended_count == 5:
            return GESTURES["open_palm"]
        elif fingers_extended[0] and not any(fingers_extended[1:]):
            # Check thumb direction
            if lms[4].y < lms[3].y:
                return GESTURES["thumbs_up"]
            else:
                return GESTURES["thumbs_down"]
        elif fingers_extended[1] and fingers_extended[2] and not fingers_extended[3] and not fingers_extended[4]:
            return GESTURES["peace"]
        elif fingers_extended[1] and not any([fingers_extended[0], fingers_extended[2],
                                              fingers_extended[3], fingers_extended[4]]):
            return GESTURES["pointing"]
        elif fingers_extended[0] and fingers_extended[1] and not fingers_extended[2]:
            # OK sign check - thumb and index close together
            dist = np.sqrt(
                (lms[4].x - lms[8].x) ** 2 + (lms[4].y - lms[8].y) ** 2
            )
            if dist < 0.05:
                return GESTURES["ok"]
        elif fingers_extended[0] and fingers_extended[4] and not fingers_extended[1] and not fingers_extended[2] and not fingers_extended[3]:
            return GESTURES["rock"]
        elif fingers_extended[0] and fingers_extended[4]:
            return GESTURES["call"]

        return GESTURES["unknown"]

    def get_fps(self) -> float:
        elapsed = time.time() - self._start_time
        if elapsed > 0:
            return self._frame_count / elapsed
        return 0.0

    def release(self):
        if self._hands:
            self._hands.close()
            self._hands = None

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.release()

    def __del__(self):
        self.release()


class HandDrawer:
    """Draw hand landmarks and gestures on images."""

    HAND_COLORS = [(0, 255, 0), (255, 0, 255)]

    def __init__(self, joint_radius: int = 4, bone_thickness: int = 2):
        self.joint_radius = joint_radius
        self.bone_thickness = bone_thickness

    def draw(self, image: np.ndarray, hands: List[HandResult]) -> np.ndarray:
        """Draw hand landmarks on image."""
        output = image.copy()
        h, w = output.shape[:2]

        for i, hand in enumerate(hands):
            color = self.HAND_COLORS[i % len(self.HAND_COLORS)]

            # Draw connections
            for start_idx, end_idx in HAND_CONNECTIONS:
                if start_idx < len(hand.landmarks) and end_idx < len(hand.landmarks):
                    s = hand.landmarks[start_idx]
                    e = hand.landmarks[end_idx]
                    pt1 = (int(s.x * w), int(s.y * h))
                    pt2 = (int(e.x * w), int(e.y * h))
                    cv2.line(output, pt1, pt2, color, self.bone_thickness, cv2.LINE_AA)

            # Draw joints
            for lm in hand.landmarks:
                pt = (int(lm.x * w), int(lm.y * h))
                cv2.circle(output, pt, self.joint_radius, (0, 255, 255), -1, cv2.LINE_AA)

            # Draw gesture label
            if hand.bbox:
                label = f"{hand.handedness}: {hand.gesture}"
                cv2.putText(output, label,
                            (hand.bbox["x_min"], hand.bbox["y_min"] - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2, cv2.LINE_AA)

        return output

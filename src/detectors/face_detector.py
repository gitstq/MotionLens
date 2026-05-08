"""
Face Detector Module - Facial landmark detection and expression analysis.
"""

import cv2
import mediapipe as mp
import numpy as np
from typing import List, Dict, Optional, Tuple
from dataclasses import dataclass, field
import time


# Face mesh landmark names (key points)
FACE_KEY_POINTS = {
    "nose_tip": 1,
    "left_eye_center": 468,
    "right_eye_center": 473,
    "left_eye_inner": 133,
    "left_eye_outer": 33,
    "right_eye_inner": 362,
    "right_eye_outer": 263,
    "left_eyebrow_inner": 107,
    "left_eyebrow_outer": 70,
    "right_eyebrow_inner": 336,
    "right_eyebrow_outer": 300,
    "mouth_left": 61,
    "mouth_right": 291,
    "upper_lip_top": 13,
    "lower_lip_bottom": 14,
    "chin": 152,
    "forehead": 10,
    "left_cheek": 234,
    "right_cheek": 454,
}

# Face oval indices for drawing
FACE_OVAL = [10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288,
             397, 365, 379, 378, 400, 377, 152, 148, 176, 149, 150, 136,
             172, 58, 132, 93, 234, 127, 162, 21, 54, 103, 67, 109]

# Left eye indices
LEFT_EYE = [33, 7, 163, 144, 145, 153, 154, 155, 133, 173, 157, 158, 159, 160, 161, 246]
# Right eye indices
RIGHT_EYE = [362, 382, 381, 380, 374, 373, 390, 249, 263, 466, 388, 387, 386, 385, 384, 398]
# Lips outer
LIPS_OUTER = [61, 146, 91, 181, 84, 17, 314, 405, 321, 375, 291, 409, 270, 269, 267, 0, 37, 39, 40, 185]
# Lips inner
LIPS_INNER = [78, 95, 88, 178, 87, 14, 317, 402, 318, 324, 308, 415, 310, 311, 312, 13, 82, 81, 80, 191]


@dataclass
class FaceLandmark:
    """Single face landmark."""
    x: float = 0.0
    y: float = 0.0
    z: float = 0.0
    name: str = ""


@dataclass
class FaceResult:
    """Face detection result."""
    face_id: int = 0
    landmarks: List[FaceLandmark] = field(default_factory=list)
    key_points: Dict[str, Tuple[float, float, float]] = field(default_factory=dict)
    bbox: Optional[Dict] = None
    head_rotation: Optional[Dict] = None
    eye_aspect_ratio: Dict = field(default_factory=dict)
    mouth_open: float = 0.0
    confidence: float = 0.0
    timestamp: float = 0.0

    def to_dict(self) -> Dict:
        return {
            "face_id": self.face_id,
            "confidence": self.confidence,
            "timestamp": self.timestamp,
            "bbox": self.bbox,
            "head_rotation": self.head_rotation,
            "eye_aspect_ratio": self.eye_aspect_ratio,
            "mouth_open": self.mouth_open,
            "key_points": {
                name: {"x": v[0], "y": v[1], "z": v[2]}
                for name, v in self.key_points.items()
            }
        }


class FaceDetector:
    """
    Facial landmark detection and expression analysis engine.

    Detects 468 facial landmarks, analyzes head rotation,
    eye aspect ratio (blink detection), and mouth openness.
    """

    def __init__(
        self,
        max_num_faces: int = 2,
        refine_landmarks: bool = True,
        min_detection_confidence: float = 0.5,
        min_tracking_confidence: float = 0.5,
        static_image_mode: bool = False,
    ):
        self.max_num_faces = max_num_faces
        self.refine_landmarks = refine_landmarks
        self.min_detection_confidence = min_detection_confidence
        self.min_tracking_confidence = min_tracking_confidence
        self.static_image_mode = static_image_mode

        self._mp_face_mesh = mp.solutions.face_mesh
        self._face_mesh = None
        self._frame_count = 0
        self._start_time = time.time()
        self._initialize()

    def _initialize(self):
        self._face_mesh = self._mp_face_mesh.FaceMesh(
            static_image_mode=self.static_image_mode,
            max_num_faces=self.max_num_faces,
            refine_landmarks=self.refine_landmarks,
            min_detection_confidence=self.min_detection_confidence,
            min_tracking_confidence=self.min_tracking_confidence,
        )

    def detect(self, image: np.ndarray, timestamp: float = None) -> List[FaceResult]:
        """Detect faces in an image."""
        if timestamp is None:
            timestamp = time.time() - self._start_time

        h, w = image.shape[:2]
        rgb_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        results = self._face_mesh.process(rgb_image)

        face_results = []

        if results.multi_face_landmarks:
            for idx, face_landmarks in enumerate(results.multi_face_landmarks):
                face_result = self._build_face_result(
                    face_landmarks, w, h, idx, timestamp
                )
                face_results.append(face_result)

        self._frame_count += 1
        return face_results

    def _build_face_result(
        self, landmarks, width: int, height: int,
        face_id: int, timestamp: float
    ) -> FaceResult:
        """Build FaceResult from MediaPipe landmarks."""
        result = FaceResult(face_id=face_id, timestamp=timestamp)

        # All landmarks
        for i, lm in enumerate(landmarks.landmark):
            result.landmarks.append(FaceLandmark(
                x=float(lm.x), y=float(lm.y), z=float(lm.z)
            ))

        # Key points
        for name, idx in FACE_KEY_POINTS.items():
            if idx < len(landmarks.landmark):
                lm = landmarks.landmark[idx]
                result.key_points[name] = (lm.x, lm.y, lm.z)

        # Bounding box
        xs = [lm.x for lm in landmarks.landmark]
        ys = [lm.y for lm in landmarks.landmark]
        result.bbox = {
            "x_min": int(min(xs) * width),
            "y_min": int(min(ys) * height),
            "x_max": int(max(xs) * width),
            "y_max": int(max(ys) * height),
        }

        # Head rotation estimation
        result.head_rotation = self._estimate_head_rotation(result.key_points)

        # Eye aspect ratio
        result.eye_aspect_ratio = {
            "left": self._calc_eye_aspect_ratio(landmarks.landmark, LEFT_EYE),
            "right": self._calc_eye_aspect_ratio(landmarks.landmark, RIGHT_EYE),
        }

        # Mouth openness
        result.mouth_open = self._calc_mouth_openness(result.key_points)

        # Confidence
        result.confidence = 1.0  # Face mesh doesn't provide per-face confidence

        return result

    def _estimate_head_rotation(self, key_points: Dict) -> Dict:
        """Estimate head rotation from key facial points."""
        nose = key_points.get("nose_tip")
        left_eye = key_points.get("left_eye_center")
        right_eye = key_points.get("right_eye_center")
        chin = key_points.get("chin")
        forehead = key_points.get("forehead")

        if not all([nose, left_eye, right_eye, chin, forehead]):
            return {"yaw": 0.0, "pitch": 0.0, "roll": 0.0}

        # Yaw (left-right rotation)
        eye_center_x = (left_eye[0] + right_eye[0]) / 2
        yaw = (nose[0] - eye_center_x) * 100

        # Pitch (up-down rotation)
        face_height = abs(chin[1] - forehead[1])
        nose_ratio = (nose[1] - forehead[1]) / face_height if face_height > 0 else 0.5
        pitch = (nose_ratio - 0.65) * 100

        # Roll (tilt)
        roll = np.degrees(np.arctan2(right_eye[1] - left_eye[1],
                                      right_eye[0] - left_eye[0]))

        return {
            "yaw": round(float(yaw), 2),
            "pitch": round(float(pitch), 2),
            "roll": round(float(roll), 2),
        }

    def _calc_eye_aspect_ratio(self, landmarks, eye_indices: List[int) -> float:
        """Calculate Eye Aspect Ratio for blink detection."""
        if len(landmarks) < max(eye_indices) + 1:
            return 0.0

        # Vertical distances
        p1 = landmarks[eye_indices[1]]
        p2 = landmarks[eye_indices[5]]
        vertical = np.sqrt((p1.x - p2.x) ** 2 + (p1.y - p2.y) ** 2)

        p3 = landmarks[eye_indices[2]]
        p4 = landmarks[eye_indices[4]]
        vertical += np.sqrt((p3.x - p4.x) ** 2 + (p3.y - p4.y) ** 2)

        # Horizontal distance
        p5 = landmarks[eye_indices[0]]
        p6 = landmarks[eye_indices[8]]
        horizontal = np.sqrt((p5.x - p6.x) ** 2 + (p5.y - p6.y) ** 2)

        if horizontal > 0:
            return vertical / (2.0 * horizontal)
        return 0.0

    def _calc_mouth_openness(self, key_points: Dict) -> float:
        """Calculate mouth openness ratio."""
        upper_lip = key_points.get("upper_lip_top")
        lower_lip = key_points.get("lower_lip_bottom")
        mouth_left = key_points.get("mouth_left")
        mouth_right = key_points.get("mouth_right")

        if not all([upper_lip, lower_lip, mouth_left, mouth_right]):
            return 0.0

        vertical = np.sqrt(
            (upper_lip[0] - lower_lip[0]) ** 2 +
            (upper_lip[1] - lower_lip[1]) ** 2
        )
        horizontal = np.sqrt(
            (mouth_left[0] - mouth_right[0]) ** 2 +
            (mouth_left[1] - mouth_right[1]) ** 2
        )

        if horizontal > 0:
            return float(vertical / horizontal)
        return 0.0

    def get_fps(self) -> float:
        elapsed = time.time() - self._start_time
        if elapsed > 0:
            return self._frame_count / elapsed
        return 0.0

    def release(self):
        if self._face_mesh:
            self._face_mesh.close()
            self._face_mesh = None

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.release()

    def __del__(self):
        self.release()


class FaceDrawer:
    """Draw facial landmarks on images."""

    FACE_COLOR = (0, 255, 255)
    EYE_COLOR = (0, 255, 0)
    LIP_COLOR = (0, 0, 255)
    OVAL_COLOR = (255, 200, 0)

    def __init__(self, draw_mesh: bool = True, draw_oval: bool = True,
                 draw_eyes: bool = True, draw_lips: bool = True):
        self.draw_mesh = draw_mesh
        self.draw_oval = draw_oval
        self.draw_eyes = draw_eyes
        self.draw_lips = draw_lips

    def draw(self, image: np.ndarray, faces: List[FaceResult]) -> np.ndarray:
        """Draw face landmarks on image."""
        output = image.copy()
        h, w = output.shape[:2]

        for face in faces:
            if self.draw_oval and len(face.landmarks) >= max(FACE_OVAL) + 1:
                for i in range(len(FACE_OVAL)):
                    idx1 = FACE_OVAL[i]
                    idx2 = FACE_OVAL[(i + 1) % len(FACE_OVAL)]
                    if idx1 < len(face.landmarks) and idx2 < len(face.landmarks):
                        p1 = face.landmarks[idx1]
                        p2 = face.landmarks[idx2]
                        pt1 = (int(p1.x * w), int(p1.y * h))
                        pt2 = (int(p2.x * w), int(p2.y * h))
                        cv2.line(output, pt1, pt2, self.OVAL_COLOR, 1, cv2.LINE_AA)

            if self.draw_eyes:
                for eye_indices in [LEFT_EYE, RIGHT_EYE]:
                    for i in range(len(eye_indices)):
                        idx1 = eye_indices[i]
                        idx2 = eye_indices[(i + 1) % len(eye_indices)]
                        if idx1 < len(face.landmarks) and idx2 < len(face.landmarks):
                            p1 = face.landmarks[idx1]
                            p2 = face.landmarks[idx2]
                            pt1 = (int(p1.x * w), int(p1.y * h))
                            pt2 = (int(p2.x * w), int(p2.y * h))
                            cv2.line(output, pt1, pt2, self.EYE_COLOR, 1, cv2.LINE_AA)

            if self.draw_lips:
                for lip_indices in [LIPS_OUTER, LIPS_INNER]:
                    for i in range(len(lip_indices)):
                        idx1 = lip_indices[i]
                        idx2 = lip_indices[(i + 1) % len(lip_indices)]
                        if idx1 < len(face.landmarks) and idx2 < len(face.landmarks):
                            p1 = face.landmarks[idx1]
                            p2 = face.landmarks[idx2]
                            pt1 = (int(p1.x * w), int(p1.y * h))
                            pt2 = (int(p2.x * w), int(p2.y * h))
                            cv2.line(output, pt1, pt2, self.LIP_COLOR, 1, cv2.LINE_AA)

            # Draw key points
            for name, (x, y, z) in face.key_points.items():
                pt = (int(x * w), int(y * h))
                cv2.circle(output, pt, 2, self.FACE_COLOR, -1, cv2.LINE_AA)

            # Draw info
            if face.bbox:
                info_text = f"Yaw:{face.head_rotation['yaw']:.1f} Pitch:{face.head_rotation['pitch']:.1f}"
                cv2.putText(output, info_text,
                            (face.bbox["x_min"], face.bbox["y_min"] - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, self.FACE_COLOR, 1,
                            cv2.LINE_AA)

        return output

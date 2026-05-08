"""
Unit tests for MotionLens.
"""

import unittest
import sys
import os
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'src'))


class TestUtils(unittest.TestCase):
    """Test utility functions."""

    def test_calculate_angle(self):
        from utils import calculate_angle
        # 90 degree angle
        angle = calculate_angle((0, 0), (1, 0), (1, 1))
        self.assertAlmostEqual(angle, 90.0, places=1)

        # 180 degree angle
        angle = calculate_angle((0, 0), (1, 0), (2, 0))
        self.assertAlmostEqual(angle, 180.0, places=1)

        # 45 degree angle (above the line)
        angle = calculate_angle((0, 0), (1, 0), (0.5, -0.5))
        self.assertAlmostEqual(angle, 45.0, places=0)

    def test_calculate_distance(self):
        from utils import calculate_distance
        dist = calculate_distance((0, 0), (3, 4))
        self.assertAlmostEqual(dist, 5.0, places=2)

    def test_normalize_landmarks(self):
        from utils import normalize_landmarks
        landmarks = [{"x": 0.5, "y": 0.5, "z": 0.0, "visibility": 1.0}]
        normalized = normalize_landmarks(landmarks, 640, 480)
        self.assertAlmostEqual(normalized[0]["x"], 320.0)
        self.assertAlmostEqual(normalized[0]["y"], 240.0)

    def test_smooth_landmarks(self):
        from utils import smooth_landmarks
        history = [
            [{"x": 0.0, "y": 0.0, "z": 0.0, "visibility": 1.0}],
            [{"x": 1.0, "y": 1.0, "z": 0.0, "visibility": 1.0}],
        ]
        smoothed = smooth_landmarks(history, alpha=0.5)
        self.assertAlmostEqual(smoothed[0]["x"], 0.5)
        self.assertAlmostEqual(smoothed[0]["y"], 0.5)

    def test_get_body_angles(self):
        from utils import get_body_angles
        landmarks = [{"x": 0, "y": 0, "z": 0}] * 33
        angles = get_body_angles(landmarks)
        self.assertIn("left_elbow", angles)
        self.assertIn("right_knee", angles)
        self.assertIsInstance(angles["left_elbow"], float)

    def test_estimate_speed(self):
        from utils import estimate_speed
        prev = [{"x": 0.0, "y": 0.0, "z": 0.0}] * 33
        curr = [{"x": 1.0, "y": 0.0, "z": 0.0}] * 33
        speeds = estimate_speed(prev, curr, dt=1.0)
        self.assertIn("nose", speeds)
        self.assertAlmostEqual(speeds["nose"], 1.0, places=2)


class TestExporters(unittest.TestCase):
    """Test data exporters."""

    def setUp(self):
        self.test_frames = [{
            "frame_index": 0,
            "timestamp": 0.0,
            "fps": 30.0,
            "image_size": {"width": 640, "height": 480},
            "num_persons": 1,
            "poses": [{
                "person_id": 0,
                "confidence": 0.95,
                "timestamp": 0.0,
                "bbox": {"x_min": 100, "y_min": 50, "x_max": 400, "y_max": 450,
                         "width": 300, "height": 400},
                "landmarks": [
                    {"name": "nose", "x": 0.5, "y": 0.3, "z": 0.0, "visibility": 0.99},
                    {"name": "left_shoulder", "x": 0.4, "y": 0.4, "z": 0.0, "visibility": 0.95},
                ]
            }]
        }]

    def test_json_export(self):
        from exporters import JSONExporter
        import tempfile
        with tempfile.NamedTemporaryFile(suffix='.json', delete=False) as f:
            path = f.name
        result = JSONExporter.export(self.test_frames, path)
        self.assertTrue(os.path.exists(result))
        with open(result) as f:
            data = f.read()
        self.assertIn("version", data) and self.assertIn("frames", data)
        os.unlink(path)

    def test_csv_export(self):
        from exporters import CSVExporter
        import tempfile
        with tempfile.NamedTemporaryFile(suffix='.csv', delete=False) as f:
            path = f.name
        result = CSVExporter.export(self.test_frames, path)
        self.assertTrue(os.path.exists(result))
        with open(result) as f:
            content = f.read()
        self.assertIn("frame_index", content)
        self.assertIn("nose", content)
        os.unlink(path)

    def test_bvh_export(self):
        from exporters import BVHExporter
        import tempfile
        with tempfile.NamedTemporaryFile(suffix='.bvh', delete=False) as f:
            path = f.name
        exporter = BVHExporter(frame_time=1.0/30)
        result = exporter.export(self.test_frames, path)
        self.assertTrue(os.path.exists(result))
        with open(result) as f:
            content = f.read()
        self.assertIn("HIERARCHY", content)
        self.assertIn("MOTION", content)
        os.unlink(path)


class TestPoseDetector(unittest.TestCase):
    """Test pose detector (without camera)."""

    def test_pose_detector_init(self):
        from detectors import PoseDetector, JOINT_NAMES, SKELETON_BONES
        self.assertEqual(len(JOINT_NAMES), 33)
        self.assertGreater(len(SKELETON_BONES), 10)

    def test_pose_result(self):
        from detectors import PoseResult, PoseLandmark
        result = PoseResult(person_id=0, confidence=0.9)
        result.landmarks = [
            PoseLandmark(x=0.5, y=0.3, z=0.0, visibility=0.9, name="nose"),
            PoseLandmark(x=0.4, y=0.4, z=0.0, visibility=0.8, name="left_shoulder"),
        ]
        d = result.to_dict()
        self.assertEqual(d["person_id"], 0)
        self.assertEqual(len(d["landmarks"]), 2)
        self.assertEqual(d["landmarks"][0]["name"], "nose")

    def test_frame_result(self):
        from detectors import FrameResult
        result = FrameResult(frame_index=0, fps=30.0)
        d = result.to_dict()
        self.assertEqual(d["frame_index"], 0)
        self.assertEqual(d["num_persons"], 0)


if __name__ == "__main__":
    unittest.main()

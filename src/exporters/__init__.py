"""
Data Exporters - Export motion capture data to various formats.
"""

import json
import csv
import math
import os
from typing import List, Dict, Any, Optional
from dataclasses import asdict


class JSONExporter:
    """Export motion data to JSON format."""

    @staticmethod
    def export(frames: List[Dict], output_path: str, pretty: bool = True) -> str:
        """
        Export frame data to JSON file.

        Args:
            frames: List of frame result dictionaries
            output_path: Output file path
            pretty: If True, use indented formatting

        Returns:
            Output file path
        """
        data = {
            "version": "1.0.0",
            "total_frames": len(frames),
            "fps": frames[0].get("fps", 30) if frames else 30,
            "frames": frames
        }

        indent = 2 if pretty else None
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(data, f, indent=indent, ensure_ascii=False, default=str)

        return output_path


class CSVExporter:
    """Export motion data to CSV format."""

    @staticmethod
    def export(frames: List[Dict], output_path: str) -> str:
        """
        Export landmark data to CSV file.

        Args:
            frames: List of frame result dictionaries
            output_path: Output file path

        Returns:
            Output file path
        """
        if not frames:
            return output_path

        with open(output_path, 'w', newline='', encoding='utf-8') as f:
            writer = csv.writer(f)

            # Header
            header = ["frame_index", "timestamp", "person_id", "joint_name",
                       "x", "y", "z", "visibility"]
            writer.writerow(header)

            # Data rows
            for frame in frames:
                frame_idx = frame.get("frame_index", 0)
                timestamp = frame.get("timestamp", 0)
                for pose in frame.get("poses", []):
                    person_id = pose.get("person_id", 0)
                    for lm in pose.get("landmarks", []):
                        writer.writerow([
                            frame_idx,
                            f"{timestamp:.4f}",
                            person_id,
                            lm.get("name", ""),
                            f"{lm.get('x', 0):.6f}",
                            f"{lm.get('y', 0):.6f}",
                            f"{lm.get('z', 0):.6f}",
                            f"{lm.get('visibility', 0):.4f}",
                        ])

        return output_path


class BVHExporter:
    """
    Export motion data to BVH (Biovision Hierarchy) format.

    BVH is a standard format for skeletal animation data,
    compatible with Blender, Maya, 3ds Max, Unity, etc.
    """

    # Standard BVH skeleton hierarchy
    SKELETON_HIERARCHY = {
        "name": "Hips",
        "offset": [0, 0, 0],
        "channels": ["Xposition", "Yposition", "Zposition",
                     "Zrotation", "Xrotation", "Yrotation"],
        "children": [
            {
                "name": "Spine",
                "offset": [0, 10, 0],
                "channels": ["Zrotation", "Xrotation", "Yrotation"],
                "children": [
                    {
                        "name": "Chest",
                        "offset": [0, 10, 0],
                        "channels": ["Zrotation", "Xrotation", "Yrotation"],
                        "children": [
                            {
                                "name": "Neck",
                                "offset": [0, 10, 0],
                                "channels": ["Zrotation", "Xrotation", "Yrotation"],
                                "children": [
                                    {
                                        "name": "Head",
                                        "offset": [0, 10, 0],
                                        "channels": ["Zrotation", "Xrotation", "Yrotation"],
                                        "children": []
                                    }
                                ]
                            },
                            {
                                "name": "LeftShoulder",
                                "offset": [-10, 0, 0],
                                "channels": ["Zrotation", "Xrotation", "Yrotation"],
                                "children": [
                                    {
                                        "name": "LeftArm",
                                        "offset": [-10, 0, 0],
                                        "channels": ["Zrotation", "Xrotation", "Yrotation"],
                                        "children": [
                                            {
                                                "name": "LeftForeArm",
                                                "offset": [-10, 0, 0],
                                                "channels": ["Zrotation", "Xrotation", "Yrotation"],
                                                "children": [
                                                    {
                                                        "name": "LeftHand",
                                                        "offset": [-10, 0, 0],
                                                        "channels": ["Zrotation", "Xrotation", "Yrotation"],
                                                        "children": []
                                                    }
                                                ]
                                            }
                                        ]
                                    }
                                ]
                            },
                            {
                                "name": "RightShoulder",
                                "offset": [10, 0, 0],
                                "channels": ["Zrotation", "Xrotation", "Yrotation"],
                                "children": [
                                    {
                                        "name": "RightArm",
                                        "offset": [10, 0, 0],
                                        "channels": ["Zrotation", "Xrotation", "Yrotation"],
                                        "children": [
                                            {
                                                "name": "RightForeArm",
                                                "offset": [10, 0, 0],
                                                "channels": ["Zrotation", "Xrotation", "Yrotation"],
                                                "children": [
                                                    {
                                                        "name": "RightHand",
                                                        "offset": [10, 0, 0],
                                                        "channels": ["Zrotation", "Xrotation", "Yrotation"],
                                                        "children": []
                                                    }
                                                ]
                                            }
                                        ]
                                    }
                                ]
                            }
                        ]
                    }
                ]
            },
            {
                "name": "LeftUpLeg",
                "offset": [-5, 0, 0],
                "channels": ["Zrotation", "Xrotation", "Yrotation"],
                "children": [
                    {
                        "name": "LeftLeg",
                        "offset": [0, -15, 0],
                        "channels": ["Zrotation", "Xrotation", "Yrotation"],
                        "children": [
                            {
                                "name": "LeftFoot",
                                "offset": [0, -15, 0],
                                "channels": ["Zrotation", "Xrotation", "Yrotation"],
                                "children": []
                            }
                        ]
                    }
                ]
            },
            {
                "name": "RightUpLeg",
                "offset": [5, 0, 0],
                "channels": ["Zrotation", "Xrotation", "Yrotation"],
                "children": [
                    {
                        "name": "RightLeg",
                        "offset": [0, -15, 0],
                        "channels": ["Zrotation", "Xrotation", "Yrotation"],
                        "children": [
                            {
                                "name": "RightFoot",
                                "offset": [0, -15, 0],
                                "channels": ["Zrotation", "Xrotation", "Yrotation"],
                                "children": []
                            }
                        ]
                    }
                ]
            }
        ]
    }

    def __init__(self, frame_time: float = 1.0 / 30):
        self.frame_time = frame_time

    def export(self, frames: List[Dict], output_path: str) -> str:
        """
        Export motion data to BVH file.

        Args:
            frames: List of frame result dictionaries
            output_path: Output file path

        Returns:
            Output file path
        """
        lines = []

        # HIERARCHY section
        lines.append("HIERARCHY")
        self._write_joint(lines, self.SKELETON_HIERARCHY, 0)

        # MOTION section
        lines.append("MOTION")
        lines.append(f"Frames: {len(frames)}")
        lines.append(f"Frame Time: {self.frame_time:.6f}")

        # Count total channels
        num_channels = self._count_channels(self.SKELETON_HIERARCHY)

        # Frame data
        for frame in frames:
            motion_data = self._extract_motion_data(frame, num_channels)
            lines.append(" ".join(f"{v:.6f}" for v in motion_data))

        with open(output_path, 'w', encoding='utf-8') as f:
            f.write('\n'.join(lines))

        return output_path

    def _write_joint(self, lines: List[str], joint: Dict, indent: int):
        """Write joint hierarchy to BVH format."""
        prefix = "\t" * indent
        name = joint["name"]

        if not joint.get("children"):
            # End site
            lines.append(f"{prefix}JOINT {name}")
            lines.append(f"{prefix}{{")
            lines.append(f"{prefix}\tOFFSET {' '.join(f'{v:.4f}' for v in joint['offset'])}")
            lines.append(f"{prefix}\tCHANNELS {len(joint['channels'])} {' '.join(joint['channels'])}")
            lines.append(f"{prefix}\tEnd Site")
            lines.append(f"{prefix}\t{{")
            lines.append(f"{prefix}\t\tOFFSET 0.0 0.0 0.0")
            lines.append(f"{prefix}\t}}")
            lines.append(f"{prefix}}}")
        else:
            lines.append(f"{prefix}ROOT {name}" if indent == 0 else f"{prefix}JOINT {name}")
            lines.append(f"{prefix}{{")
            lines.append(f"{prefix}\tOFFSET {' '.join(f'{v:.4f}' for v in joint['offset'])}")
            lines.append(f"{prefix}\tCHANNELS {len(joint['channels'])} {' '.join(joint['channels'])}")
            for child in joint["children"]:
                self._write_joint(lines, child, indent + 1)
            lines.append(f"{prefix}}}")

    def _count_channels(self, joint: Dict) -> int:
        """Count total number of channels in skeleton."""
        count = len(joint.get("channels", []))
        for child in joint.get("children", []):
            count += self._count_channels(child)
        return count

    def _extract_motion_data(self, frame: Dict, num_channels: int) -> List[float]:
        """Extract motion data from frame for BVH format."""
        data = [0.0] * num_channels

        if not frame.get("poses"):
            return data

        pose = frame["poses"][0]
        landmarks = pose.get("landmarks", [])

        # Map landmarks to BVH channels
        landmark_map = {
            0: 0,   # nose -> root position
            23: 0,  # left hip -> hips
            24: 0,  # right hip -> hips
            11: 6,  # left shoulder
            12: 9,  # right shoulder
            13: 12, # left elbow
            14: 15, # right elbow
            15: 18, # left wrist
            16: 21, # right wrist
            25: 24, # left knee
            26: 27, # right knee
            27: 30, # left ankle
            28: 33, # right ankle
        }

        # Set root position from hips
        if len(landmarks) > 24:
            hip_l = landmarks[23] if len(landmarks) > 23 else None
            hip_r = landmarks[24] if len(landmarks) > 24 else None
            if hip_l and hip_r:
                data[0] = (hip_l["x"] + hip_r["x"]) / 2 * 100
                data[1] = -((hip_l["y"] + hip_r["y"]) / 2 * 100)
                data[2] = -((hip_l["z"] + hip_r["z"]) / 2 * 100)

        return data


def export_data(
    frames: List[Dict],
    output_path: str,
    format: str = "json",
    fps: float = 30.0,
) -> str:
    """
    Export motion capture data to specified format.

    Args:
        frames: List of frame data dictionaries
        output_path: Output file path (extension auto-added if missing)
        format: Export format ("json", "csv", "bvh")
        fps: Frames per second (for BVH export)

    Returns:
        Actual output file path
    """
    # Auto-add extension
    ext_map = {"json": ".json", "csv": ".csv", "bvh": ".bvh"}
    if not any(output_path.endswith(ext) for ext in ext_map.values()):
        output_path += ext_map.get(format, ".json")

    # Ensure directory exists
    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)

    if format == "json":
        return JSONExporter.export(frames, output_path)
    elif format == "csv":
        return CSVExporter.export(frames, output_path)
    elif format == "bvh":
        exporter = BVHExporter(frame_time=1.0 / fps)
        return exporter.export(frames, output_path)
    else:
        raise ValueError(f"Unsupported export format: {format}")

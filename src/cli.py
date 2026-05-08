"""
MotionLens - Lightweight AI Motion Capture & Analysis Engine
Lightweight AI-Powered Motion Capture, Pose Estimation & Skeleton Tracking Engine

A zero-heavy-dependency Python library for real-time human pose estimation,
skeleton tracking, gesture recognition, facial landmark detection, and
motion data export (BVH/JSON/CSV).
"""

import argparse
import sys
import os

# Add src to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def main():
    """Main entry point for MotionLens CLI."""
    parser = argparse.ArgumentParser(
        prog="motionlens",
        description="MotionLens - Lightweight AI Motion Capture & Analysis Engine",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  motionlens camera                   Start real-time capture from webcam
  motionlens camera --camera 1        Use specific camera index
  motionlens video input.mp4          Process a video file
  motionlens video input.mp4 --export bvh  Export as BVH file
  motionlens image photo.jpg          Analyze a single image
  motionlens web                      Launch web dashboard
  motionlens demo                     Run built-in demo
        """
    )

    subparsers = parser.add_subparsers(dest="command", help="Available commands")

    # Camera command
    cam_parser = subparsers.add_parser("camera", help="Real-time capture from camera")
    cam_parser.add_argument("--camera", type=int, default=0, help="Camera index (default: 0)")
    cam_parser.add_argument("--resolution", type=str, default="1280x720", help="Resolution WxH (default: 1280x720)")
    cam_parser.add_argument("--fps", type=int, default=30, help="Target FPS (default: 30)")
    cam_parser.add_argument("--model", type=str, default="pose_landmark_heavy",
                            choices=["pose_landmark_lite", "pose_landmark_full", "pose_landmark_heavy"],
                            help="Pose detection model (default: pose_landmark_heavy)")
    cam_parser.add_argument("--max-persons", type=int, default=3, help="Max persons to track (default: 3)")
    cam_parser.add_argument("--show-skeleton", action="store_true", default=True, help="Show skeleton overlay")
    cam_parser.add_argument("--show-bbox", action="store_true", default=False, help="Show bounding boxes")
    cam_parser.add_argument("--show-fps", action="store_true", default=True, help="Show FPS counter")
    cam_parser.add_argument("--export", type=str, default=None,
                            choices=["json", "csv", "bvh"], help="Export format")
    cam_parser.add_argument("--output", type=str, default=None, help="Output file path")
    cam_parser.add_argument("--no-display", action="store_true", help="Run without GUI display")

    # Video command
    vid_parser = subparsers.add_parser("video", help="Process a video file")
    vid_parser.add_argument("input", type=str, help="Input video file path")
    vid_parser.add_argument("--model", type=str, default="pose_landmark_heavy",
                            choices=["pose_landmark_lite", "pose_landmark_full", "pose_landmark_heavy"],
                            help="Pose detection model")
    vid_parser.add_argument("--max-persons", type=int, default=3, help="Max persons to track")
    vid_parser.add_argument("--export", type=str, default="json",
                            choices=["json", "csv", "bvh"], help="Export format")
    vid_parser.add_argument("--output", type=str, default=None, help="Output file path")
    vid_parser.add_argument("--skip-frames", type=int, default=0, help="Process every N frames")
    vid_parser.add_argument("--no-display", action="store_true", help="Run without GUI display")

    # Image command
    img_parser = subparsers.add_parser("image", help="Analyze a single image")
    img_parser.add_argument("input", type=str, help="Input image file path")
    img_parser.add_argument("--model", type=str, default="pose_landmark_heavy",
                            choices=["pose_landmark_lite", "pose_landmark_full", "pose_landmark_heavy"],
                            help="Pose detection model")
    img_parser.add_argument("--export", type=str, default="json",
                            choices=["json", "csv"], help="Export format")
    img_parser.add_argument("--output", type=str, default=None, help="Output file path")
    img_parser.add_argument("--show", action="store_true", default=True, help="Display result")

    # Web command
    web_parser = subparsers.add_parser("web", help="Launch web dashboard")
    web_parser.add_argument("--host", type=str, default="0.0.0.0", help="Web server host")
    web_parser.add_argument("--port", type=int, default=8765, help="Web server port")
    web_parser.add_argument("--camera", type=int, default=0, help="Camera index")

    # Demo command
    demo_parser = subparsers.add_parser("demo", help="Run built-in demo")
    demo_parser.add_argument("--type", type=str, default="pose",
                             choices=["pose", "hands", "face", "full"],
                             help="Demo type (default: pose)")

    # Version
    parser.add_argument("--version", action="version", version="MotionLens v1.0.0")

    args = parser.parse_args()

    if not args.command:
        parser.print_help()
        sys.exit(0)

    # Execute command
    try:
        if args.command == "camera":
            from .commands.camera import run_camera
            run_camera(args)
        elif args.command == "video":
            from .commands.video import run_video
            run_video(args)
        elif args.command == "image":
            from .commands.image import run_image
            run_image(args)
        elif args.command == "web":
            from .commands.web import run_web
            run_web(args)
        elif args.command == "demo":
            from .commands.demo import run_demo
            run_demo(args)
    except ImportError as e:
        print(f"Error: Missing dependency - {e}")
        print("Please install required dependencies:")
        print("  pip install opencv-python mediapipe numpy flask")
        sys.exit(1)
    except KeyboardInterrupt:
        print("\nMotionLens stopped by user.")
        sys.exit(0)
    except Exception as e:
        print(f"Error: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()

"""
CLI Commands - Camera, Video, Image, Web, Demo command implementations.
"""

import sys
import os
import time
import cv2

# Ensure parent directory is in path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def run_camera(args):
    """Run real-time camera capture mode."""
    from detectors.pose_detector import PoseDetector, SkeletonDrawer
    from exporters import export_data

    # Parse resolution
    try:
        w, h = map(int, args.resolution.split('x'))
    except ValueError:
        w, h = 1280, 720

    # Initialize camera
    cap = cv2.VideoCapture(args.camera)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, w)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, h)
    cap.set(cv2.CAP_PROP_FPS, args.fps)

    if not cap.isOpened():
        print(f"Error: Cannot open camera {args.camera}")
        sys.exit(1)

    actual_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    actual_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    print(f"MotionLens Camera Mode")
    print(f"  Camera: {args.camera} | Resolution: {actual_w}x{actual_h}")
    print(f"  Model: {args.model} | Max Persons: {args.max_persons}")
    print(f"  Press 'q' to quit | 's' to screenshot | 'e' to export")
    print("-" * 50)

    # Initialize detector
    model_complexity = {"pose_landmark_lite": 0, "pose_landmark_full": 1,
                        "pose_landmark_heavy": 2}.get(args.model, 2)

    detector = PoseDetector(
        model_complexity=model_complexity,
        max_persons=args.max_persons,
    )
    drawer = SkeletonDrawer(
        show_joints=args.show_skeleton,
        show_bones=args.show_skeleton,
    )

    all_frames = []
    recording = False

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                print("Warning: Failed to read frame, retrying...")
                time.sleep(0.1)
                continue

            # Detect poses
            result = detector.detect(frame)

            # Draw overlay
            if args.show_skeleton:
                frame = drawer.draw(frame, result)

            if args.show_fps:
                frame = SkeletonDrawer.draw_fps(frame, result.fps)

            # Show info
            info = {
                "Persons": len(result.poses),
                "Frame": result.frame_index,
            }
            if result.poses:
                info["Confidence"] = f"{result.poses[0].confidence:.2f}"
            frame = SkeletonDrawer.draw_info(frame, info)

            # Display
            if not args.no_display:
                cv2.imshow("MotionLens - Press 'q' to quit", frame)

            # Record frames for export
            if recording or args.export:
                all_frames.append(result.to_dict())

            # Key handling
            if not args.no_display:
                key = cv2.waitKey(1) & 0xFF
                if key == ord('q'):
                    break
                elif key == ord('s'):
                    filename = f"motionlens_capture_{int(time.time())}.png"
                    cv2.imwrite(filename, frame)
                    print(f"Screenshot saved: {filename}")
                elif key == ord('e'):
                    recording = not recording
                    print(f"Recording: {'ON' if recording else 'OFF'}")

    finally:
        cap.release()
        cv2.destroyAllWindows()
        detector.release()

        # Export if requested
        if args.export and all_frames:
            output = args.output or f"motionlens_capture_{int(time.time())}"
            path = export_data(all_frames, output, args.export, args.fps)
            print(f"Data exported: {path} ({len(all_frames)} frames)")

        print(f"Session ended. Total frames processed: {detector._frame_count}")


def run_video(args):
    """Process a video file."""
    from detectors.pose_detector import PoseDetector, SkeletonDrawer
    from exporters import export_data

    if not os.path.exists(args.input):
        print(f"Error: File not found: {args.input}")
        sys.exit(1)

    cap = cv2.VideoCapture(args.input)
    if not cap.isOpened():
        print(f"Error: Cannot open video: {args.input}")
        sys.exit(1)

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    print(f"MotionLens Video Mode")
    print(f"  Input: {args.input}")
    print(f"  Resolution: {w}x{h} | FPS: {fps:.1f} | Frames: {total_frames}")
    print(f"  Export: {args.export}")
    print("-" * 50)

    model_complexity = {"pose_landmark_lite": 0, "pose_landmark_full": 1,
                        "pose_landmark_heavy": 2}.get(args.model, 2)

    detector = PoseDetector(
        model_complexity=model_complexity,
        max_persons=args.max_persons,
        static_image_mode=True,
    )
    drawer = SkeletonDrawer()

    all_frames = []
    frame_idx = 0
    start_time = time.time()

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            if args.skip_frames > 0 and frame_idx % args.skip_frames != 0:
                frame_idx += 1
                continue

            timestamp = frame_idx / fps
            result = detector.detect(frame, timestamp)

            if not args.no_display:
                display = drawer.draw(frame, result)
                display = SkeletonDrawer.draw_fps(display, result.fps)

                # Progress
                progress = (frame_idx + 1) / total_frames * 100
                cv2.putText(display, f"Frame: {frame_idx}/{total_frames} ({progress:.1f}%)",
                            (10, h - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                            (255, 255, 255), 1, cv2.LINE_AA)
                cv2.imshow("MotionLens - Video Processing", display)

                key = cv2.waitKey(1) & 0xFF
                if key == ord('q'):
                    print("Processing cancelled by user.")
                    break

            all_frames.append(result.to_dict())
            frame_idx += 1

            # Progress output every 100 frames
            if frame_idx % 100 == 0:
                elapsed = time.time() - start_time
                current_fps = frame_idx / elapsed if elapsed > 0 else 0
                print(f"  Processed {frame_idx}/{total_frames} frames "
                      f"({frame_idx/total_frames*100:.1f}%) - {current_fps:.1f} fps")

    finally:
        cap.release()
        cv2.destroyAllWindows()
        detector.release()

        elapsed = time.time() - start_time
        print(f"\nProcessing complete: {frame_idx} frames in {elapsed:.1f}s "
              f"({frame_idx/elapsed:.1f} fps)")

        # Export
        if all_frames:
            output = args.output or os.path.splitext(args.input)[0]
            path = export_data(all_frames, output, args.export, fps)
            print(f"Data exported: {path} ({len(all_frames)} frames)")


def run_image(args):
    """Analyze a single image."""
    from detectors.pose_detector import PoseDetector, SkeletonDrawer
    from exporters import export_data

    if not os.path.exists(args.input):
        print(f"Error: File not found: {args.input}")
        sys.exit(1)

    image = cv2.imread(args.input)
    if image is None:
        print(f"Error: Cannot read image: {args.input}")
        sys.exit(1)

    h, w = image.shape[:2]
    print(f"MotionLens Image Mode")
    print(f"  Input: {args.input} ({w}x{h})")
    print("-" * 50)

    model_complexity = {"pose_landmark_lite": 0, "pose_landmark_full": 1,
                        "pose_landmark_heavy": 2}.get(args.model, 2)

    detector = PoseDetector(
        model_complexity=model_complexity,
        static_image_mode=True,
    )
    drawer = SkeletonDrawer(show_labels=True)

    result = detector.detect(image)
    annotated = drawer.draw(image, result)

    # Print results
    print(f"  Persons detected: {len(result.poses)}")
    for pose in result.poses:
        print(f"    Person {pose.person_id}: confidence={pose.confidence:.3f}")
        if pose.bbox:
            print(f"      BBox: {pose.bbox}")
        visible_joints = sum(1 for lm in pose.landmarks if lm.visibility > 0.5)
        print(f"      Visible joints: {visible_joints}/{len(pose.landmarks)}")

    # Export
    if args.export:
        output = args.output or os.path.splitext(args.input)[0]
        path = export_data([result.to_dict()], output, args.export)
        print(f"  Data exported: {path}")

    # Save annotated image
    output_img = os.path.splitext(args.input)[0] + "_annotated.png"
    cv2.imwrite(output_img, annotated)
    print(f"  Annotated image saved: {output_img}")

    # Display
    if args.show:
        cv2.imshow("MotionLens - Image Analysis", annotated)
        print("  Press any key to close...")
        cv2.waitKey(0)
        cv2.destroyAllWindows()

    detector.release()


def run_web(args):
    """Launch web dashboard."""
    try:
        from web.app import create_app
    except ImportError:
        print("Error: Flask is required for web mode.")
        print("  Install with: pip install flask")
        sys.exit(1)

    app = create_app(camera_index=args.camera)
    print(f"MotionLens Web Dashboard")
    print(f"  URL: http://localhost:{args.port}")
    print(f"  Camera: {args.camera}")
    print("-" * 50)

    app.run(host=args.host, port=args.port, debug=False, threaded=True)


def run_demo(args):
    """Run built-in demo."""
    import numpy as np

    print(f"MotionLens Demo Mode - Type: {args.type}")
    print("-" * 50)

    if args.type == "pose":
        from detectors.pose_detector import PoseDetector, SkeletonDrawer

        print("Creating synthetic pose demo...")
        detector = PoseDetector(model_complexity=1)

        # Create a synthetic test image
        test_image = np.zeros((480, 640, 3), dtype=np.uint8)
        cv2.putText(test_image, "MotionLens Pose Demo", (100, 240),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.5, (255, 255, 255), 2)

        result = detector.detect(test_image)
        print(f"  Detection result: {len(result.poses)} poses found")
        print(f"  FPS: {result.fps:.1f}")

        # Test with random noise image
        noise = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)
        result2 = detector.detect(noise)
        print(f"  Noise test: {len(result2.poses)} poses found")

        detector.release()
        print("Pose demo completed successfully!")

    elif args.type == "hands":
        from detectors.hand_detector import HandDetector

        print("Creating hand detection demo...")
        detector = HandDetector()

        test_image = np.zeros((480, 640, 3), dtype=np.uint8)
        results = detector.detect(test_image)
        print(f"  Detection result: {len(results)} hands found")
        print(f"  FPS: {detector.get_fps():.1f}")

        detector.release()
        print("Hand demo completed successfully!")

    elif args.type == "face":
        from detectors.face_detector import FaceDetector

        print("Creating face detection demo...")
        detector = FaceDetector()

        test_image = np.zeros((480, 640, 3), dtype=np.uint8)
        results = detector.detect(test_image)
        print(f"  Detection result: {len(results)} faces found")
        print(f"  FPS: {detector.get_fps():.1f}")

        detector.release()
        print("Face demo completed successfully!")

    elif args.type == "full":
        from detectors.pose_detector import PoseDetector
        from detectors.hand_detector import HandDetector
        from detectors.face_detector import FaceDetector

        print("Running full pipeline demo...")

        test_image = np.zeros((480, 640, 3), dtype=np.uint8)
        cv2.putText(test_image, "MotionLens Full Demo", (120, 240),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.5, (255, 255, 255), 2)

        with PoseDetector(model_complexity=1) as pose_det:
            pose_result = pose_det.detect(test_image)
            print(f"  Pose: {len(pose_result.poses)} persons | FPS: {pose_result.fps:.1f}")

        with HandDetector() as hand_det:
            hand_results = hand_det.detect(test_image)
            print(f"  Hands: {len(hand_results)} detected | FPS: {hand_det.get_fps():.1f}")

        with FaceDetector() as face_det:
            face_results = face_det.detect(test_image)
            print(f"  Faces: {len(face_results)} detected | FPS: {face_det.get_fps():.1f}")

        print("Full demo completed successfully!")

    print("\nAll demos passed! MotionLens is ready to use.")

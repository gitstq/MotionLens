"""
Web Dashboard - Flask-based real-time visualization dashboard.
"""

import cv2
import json
import base64
import threading
import time
from flask import Flask, render_template_string, Response, jsonify

# Try to import detectors
try:
    import sys
    import os
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from detectors.pose_detector import PoseDetector, SkeletonDrawer
    DETECTORS_AVAILABLE = True
except ImportError:
    DETECTORS_AVAILABLE = False


# Global state
_camera_lock = threading.Lock()
_current_frame = None
_current_result = None
_camera_running = False
_camera_thread = None


HTML_TEMPLATE = """
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>MotionLens - AI Motion Capture Dashboard</title>
    <style>
        * { margin: 0; padding: 0; box-sizing: border-box; }
        body {
            font-family: 'Segoe UI', system-ui, -apple-system, sans-serif;
            background: #0a0a0f;
            color: #e0e0e0;
            min-height: 100vh;
        }
        .header {
            background: linear-gradient(135deg, #1a1a2e 0%, #16213e 100%);
            padding: 20px 30px;
            border-bottom: 1px solid #2a2a4a;
            display: flex;
            align-items: center;
            justify-content: space-between;
        }
        .header h1 {
            font-size: 24px;
            background: linear-gradient(90deg, #00d4ff, #7b2ff7);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
        }
        .header .status {
            display: flex;
            align-items: center;
            gap: 8px;
            font-size: 14px;
        }
        .status-dot {
            width: 10px; height: 10px;
            border-radius: 50%;
            background: #00ff88;
            animation: pulse 2s infinite;
        }
        .status-dot.offline { background: #ff4444; animation: none; }
        @keyframes pulse {
            0%, 100% { opacity: 1; }
            50% { opacity: 0.5; }
        }
        .container {
            display: grid;
            grid-template-columns: 1fr 350px;
            gap: 20px;
            padding: 20px;
            max-width: 1600px;
            margin: 0 auto;
        }
        .video-panel {
            background: #111122;
            border-radius: 12px;
            overflow: hidden;
            border: 1px solid #2a2a4a;
        }
        .video-panel img {
            width: 100%;
            display: block;
        }
        .video-controls {
            padding: 15px;
            display: flex;
            gap: 10px;
            border-top: 1px solid #2a2a4a;
        }
        .btn {
            padding: 8px 16px;
            border: 1px solid #3a3a5a;
            background: #1a1a2e;
            color: #e0e0e0;
            border-radius: 6px;
            cursor: pointer;
            font-size: 13px;
            transition: all 0.2s;
        }
        .btn:hover { background: #2a2a4e; border-color: #00d4ff; }
        .btn.active { background: #00d4ff22; border-color: #00d4ff; color: #00d4ff; }
        .sidebar {
            display: flex;
            flex-direction: column;
            gap: 15px;
        }
        .card {
            background: #111122;
            border-radius: 12px;
            padding: 18px;
            border: 1px solid #2a2a4a;
        }
        .card h3 {
            font-size: 14px;
            color: #888;
            margin-bottom: 12px;
            text-transform: uppercase;
            letter-spacing: 1px;
        }
        .stat-grid {
            display: grid;
            grid-template-columns: 1fr 1fr;
            gap: 10px;
        }
        .stat-item {
            background: #0a0a1a;
            border-radius: 8px;
            padding: 12px;
            text-align: center;
        }
        .stat-value {
            font-size: 28px;
            font-weight: 700;
            color: #00d4ff;
        }
        .stat-label {
            font-size: 11px;
            color: #666;
            margin-top: 4px;
        }
        .pose-list {
            max-height: 300px;
            overflow-y: auto;
        }
        .pose-item {
            padding: 10px;
            background: #0a0a1a;
            border-radius: 8px;
            margin-bottom: 8px;
        }
        .pose-item .name {
            font-weight: 600;
            color: #00ff88;
            margin-bottom: 4px;
        }
        .pose-item .detail {
            font-size: 12px;
            color: #888;
        }
        .confidence-bar {
            height: 4px;
            background: #1a1a2e;
            border-radius: 2px;
            margin-top: 6px;
            overflow: hidden;
        }
        .confidence-fill {
            height: 100%;
            background: linear-gradient(90deg, #00d4ff, #00ff88);
            border-radius: 2px;
            transition: width 0.3s;
        }
        .log-panel {
            background: #0a0a1a;
            border-radius: 8px;
            padding: 10px;
            font-family: 'Courier New', monospace;
            font-size: 12px;
            max-height: 200px;
            overflow-y: auto;
        }
        .log-entry { color: #666; margin-bottom: 2px; }
        .log-entry.info { color: #00d4ff; }
        .log-entry.success { color: #00ff88; }
        @media (max-width: 900px) {
            .container { grid-template-columns: 1fr; }
        }
    </style>
</head>
<body>
    <div class="header">
        <h1>MotionLens Dashboard</h1>
        <div class="status">
            <div class="status-dot" id="statusDot"></div>
            <span id="statusText">Connecting...</span>
        </div>
    </div>
    <div class="container">
        <div class="video-panel">
            <img id="videoFeed" src="/video_feed" alt="Camera Feed">
            <div class="video-controls">
                <button class="btn active" onclick="toggleCamera(this)">Camera</button>
                <button class="btn" onclick="toggleSkeleton(this)">Skeleton</button>
                <button class="btn" onclick="toggleBBox(this)">Bounding Box</button>
                <button class="btn" onclick="captureFrame()">Capture</button>
                <button class="btn" onclick="exportData()">Export JSON</button>
            </div>
        </div>
        <div class="sidebar">
            <div class="card">
                <h3>Real-time Stats</h3>
                <div class="stat-grid">
                    <div class="stat-item">
                        <div class="stat-value" id="fpsValue">0</div>
                        <div class="stat-label">FPS</div>
                    </div>
                    <div class="stat-item">
                        <div class="stat-value" id="personCount">0</div>
                        <div class="stat-label">Persons</div>
                    </div>
                    <div class="stat-item">
                        <div class="stat-value" id="frameCount">0</div>
                        <div class="stat-label">Frames</div>
                    </div>
                    <div class="stat-item">
                        <div class="stat-value" id="avgConfidence">0%</div>
                        <div class="stat-label">Avg Confidence</div>
                    </div>
                </div>
            </div>
            <div class="card">
                <h3>Detected Poses</h3>
                <div class="pose-list" id="poseList">
                    <div style="color: #666; text-align: center; padding: 20px;">
                        Waiting for detection...
                    </div>
                </div>
            </div>
            <div class="card">
                <h3>Activity Log</h3>
                <div class="log-panel" id="logPanel"></div>
            </div>
        </div>
    </div>
    <script>
        let settings = { skeleton: true, bbox: false };

        function addLog(msg, type = '') {
            const panel = document.getElementById('logPanel');
            const entry = document.createElement('div');
            entry.className = 'log-entry ' + type;
            entry.textContent = new Date().toLocaleTimeString() + ' - ' + msg;
            panel.appendChild(entry);
            panel.scrollTop = panel.scrollHeight;
        }

        function toggleCamera(btn) {
            btn.classList.toggle('active');
            addLog('Camera toggled', 'info');
        }

        function toggleSkeleton(btn) {
            btn.classList.toggle('active');
            settings.skeleton = !settings.skeleton;
            addLog('Skeleton overlay: ' + (settings.skeleton ? 'ON' : 'OFF'), 'info');
        }

        function toggleBBox(btn) {
            btn.classList.toggle('active');
            settings.bbox = !settings.bbox;
            addLog('Bounding box: ' + (settings.bbox ? 'ON' : 'OFF'), 'info');
        }

        function captureFrame() {
            fetch('/capture').then(r => r.json()).then(data => {
                addLog('Frame captured: ' + data.filename, 'success');
            });
        }

        function exportData() {
            window.open('/export/json', '_blank');
            addLog('Data export requested', 'info');
        }

        function updateStats() {
            fetch('/api/stats').then(r => r.json()).then(data => {
                document.getElementById('fpsValue').textContent = data.fps.toFixed(1);
                document.getElementById('personCount').textContent = data.num_persons;
                document.getElementById('frameCount').textContent = data.frame_count;
                document.getElementById('avgConfidence').textContent =
                    (data.avg_confidence * 100).toFixed(0) + '%';

                const dot = document.getElementById('statusDot');
                const text = document.getElementById('statusText');
                if (data.camera_active) {
                    dot.classList.remove('offline');
                    text.textContent = 'Live';
                } else {
                    dot.classList.add('offline');
                    text.textContent = 'Offline';
                }

                // Update pose list
                const poseList = document.getElementById('poseList');
                if (data.poses.length === 0) {
                    poseList.innerHTML = '<div style="color:#666;text-align:center;padding:20px;">No poses detected</div>';
                } else {
                    poseList.innerHTML = data.poses.map(p =>
                        '<div class="pose-item">' +
                        '<div class="name">Person ' + p.person_id + '</div>' +
                        '<div class="detail">Confidence: ' + (p.confidence * 100).toFixed(1) + '%</div>' +
                        '<div class="detail">Visible joints: ' + p.visible_joints + '/' + p.total_joints + '</div>' +
                        '<div class="confidence-bar"><div class="confidence-fill" style="width:' +
                        (p.confidence * 100) + '%"></div></div>' +
                        '</div>'
                    ).join('');
                }
            }).catch(() => {});
        }

        setInterval(updateStats, 200);
        addLog('MotionLens Dashboard initialized', 'success');
    </script>
</body>
</html>
"""


def create_app(camera_index=0):
    """Create Flask application."""
    app = Flask(__name__,
                template_folder=os.path.dirname(os.path.abspath(__file__)),
                static_folder=os.path.dirname(os.path.abspath(__file__)))

    _camera_index = camera_index

    @app.route('/')
    def index():
        return render_template_string(HTML_TEMPLATE)

    @app.route('/video_feed')
    def video_feed():
        def generate():
            global _camera_running, _current_frame, _current_result

            if not DETECTORS_AVAILABLE:
                # Return placeholder
                import numpy as np
                placeholder = np.zeros((480, 640, 3), dtype=np.uint8)
                cv2.putText(placeholder, "Camera not available", (150, 240),
                            cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
                _, buffer = cv2.imencode('.jpg', placeholder)
                yield (b'--frame\r\n'
                       b'Content-Type: image/jpeg\r\n\r\n' +
                       buffer.tobytes() + b'\r\n')
                return

            cap = cv2.VideoCapture(_camera_index)
            detector = PoseDetector(model_complexity=1)
            drawer = SkeletonDrawer()

            _camera_running = True

            try:
                while _camera_running:
                    ret, frame = cap.read()
                    if not ret:
                        time.sleep(0.1)
                        continue

                    result = detector.detect(frame)
                    annotated = drawer.draw(frame, result)
                    annotated = SkeletonDrawer.draw_fps(annotated, result.fps)

                    with _camera_lock:
                        _current_frame = annotated.copy()
                        _current_result = result

                    _, buffer = cv2.imencode('.jpg', annotated, [cv2.IMWRITE_JPEG_QUALITY, 80])
                    yield (b'--frame\r\n'
                           b'Content-Type: image/jpeg\r\n\r\n' +
                           buffer.tobytes() + b'\r\n')

                    time.sleep(0.01)
            finally:
                cap.release()
                detector.release()
                _camera_running = False

        return Response(generate(), mimetype='multipart/x-mixed-replace; boundary=frame')

    @app.route('/api/stats')
    def api_stats():
        global _current_result
        with _camera_lock:
            if _current_result is None:
                return jsonify({
                    "fps": 0, "num_persons": 0, "frame_count": 0,
                    "avg_confidence": 0, "poses": [], "camera_active": False
                })

            poses = []
            for p in _current_result.poses:
                visible = sum(1 for lm in p.landmarks if lm.visibility > 0.5)
                poses.append({
                    "person_id": p.person_id,
                    "confidence": p.confidence,
                    "visible_joints": visible,
                    "total_joints": len(p.landmarks),
                })

            avg_conf = (sum(p.confidence for p in _current_result.poses) /
                        len(_current_result.poses)) if _current_result.poses else 0

            return jsonify({
                "fps": _current_result.fps,
                "num_persons": len(_current_result.poses),
                "frame_count": _current_result.frame_index,
                "avg_confidence": avg_conf,
                "poses": poses,
                "camera_active": _camera_running,
            })

    @app.route('/capture')
    def capture():
        global _current_frame
        with _camera_lock:
            if _current_frame is not None:
                filename = f"capture_{int(time.time())}.png"
                cv2.imwrite(filename, _current_frame)
                return jsonify({"success": True, "filename": filename})
        return jsonify({"success": False, "error": "No frame available"})

    @app.route('/export/json')
    def export_json():
        global _current_result
        with _camera_lock:
            if _current_result is not None:
                data = _current_result.to_dict()
                return jsonify(data)
        return jsonify({"error": "No data available"})

    return app

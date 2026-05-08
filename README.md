<p align="center">
  <img src="https://img.shields.io/badge/Python-3.8+-blue.svg" alt="Python">
  <img src="https://img.shields.io/badge/License-MIT-green.svg" alt="License">
  <img src="https://img.shields.io/badge/Platform-Windows%20%7C%20macOS%20%7C%20Linux-lightgrey.svg" alt="Platform">
  <img src="https://img.shields.io/badge/Tests-12%20Passed-success.svg" alt="Tests">
</p>

<h1 align="center">🎬 MotionLens</h1>

<p align="center">
  <strong>Lightweight AI Motion Capture & Analysis Engine</strong><br>
  轻量级AI动作捕捉与分析引擎
</p>

<p align="center">
  <a href="#简体中文">简体中文</a> ·
  <a href="#繁體中文">繁體中文</a> ·
  <a href="#english">English</a>
</p>

---

<a id="简体中文"></a>

## 🎉 项目介绍

**MotionLens** 是一款轻量级的AI驱动动作捕捉与分析引擎，基于MediaPipe实现实时人体姿态估计、骨骼追踪、手势识别、面部关键点检测和动作数据导出。

### 💡 灵感来源

受GitHub Trending热门项目 [freemocap](https://github.com/freemocap/freemocap) 启发，MotionLens致力于打造一个**更轻量、更易用、零重型依赖**的动作捕捉解决方案，让开发者和创作者能够快速集成AI动作捕捉能力。

### 🌟 差异化亮点

- **零重型依赖**：仅需 `opencv-python` + `mediapipe` + `numpy`，无需复杂环境配置
- **全模态检测**：同时支持人体姿态、手势、面部关键点检测
- **多格式导出**：支持 JSON / CSV / BVH（兼容Blender/Maya/Unity）
- **Web可视化面板**：内置Flask实时仪表盘，浏览器即可查看
- **CLI一键运行**：丰富的命令行接口，支持摄像头/视频/图片/演示模式

---

## ✨ 核心特性

| 特性 | 描述 |
|------|------|
| 🦴 **骨骼追踪** | 33个人体关键点实时检测，支持多人追踪 |
| ✋ **手势识别** | 21个手部关键点，支持10+种手势分类 |
| 👤 **面部检测** | 468个面部关键点，头部姿态/眨眼/张嘴检测 |
| 📐 **角度计算** | 自动计算关节角度（肘/膝/肩/髋） |
| 📊 **速度估计** | 实时关节运动速度分析 |
| 🎬 **BVH导出** | 标准BVH骨骼动画格式，兼容主流3D软件 |
| 🌐 **Web面板** | 实时可视化仪表盘，FPS/人数/置信度监控 |
| 🖥️ **跨平台** | Windows / macOS / Linux 全平台支持 |

---

## 🚀 快速开始

### 环境要求

- Python 3.8+
- 摄像头（实时模式需要）

### 安装

```bash
# 克隆仓库
git clone https://github.com/gitstq/MotionLens.git
cd MotionLens

# 安装依赖
pip install -r requirements.txt
```

### 本地启动

```bash
# 实时摄像头捕捉
python -m src.cli camera

# 处理视频文件
python -m src.cli video input.mp4 --export json

# 分析单张图片
python -m src.cli image photo.jpg

# 启动Web仪表盘
python -m src.cli web --port 8765

# 运行内置演示
python -m src.cli demo --type full
```

---

## 📖 详细使用指南

### 摄像头模式

```bash
# 基础用法
python -m src.cli camera

# 指定摄像头和分辨率
python -m src.cli camera --camera 1 --resolution 1920x1080

# 使用轻量模型提升FPS
python -m src.cli camera --model pose_landmark_lite

# 录制并导出BVH动画
python -m src.cli camera --export bvh --output my_motion
```

### 视频处理模式

```bash
# 处理视频并导出JSON
python -m src.cli video dance.mp4 --export json

# 每5帧处理一次（加速处理）
python -m src.cli video long_video.mp4 --skip-frames 5

# 导出CSV格式
python -m src.cli video action.mp4 --export csv
```

### 图片分析模式

```bash
# 分析图片并保存标注结果
python -m src.cli image pose.jpg

# 导出检测数据
python -m src.cli image pose.jpg --export json
```

### Web仪表盘

```bash
# 启动Web面板（默认端口8765）
python -m src.cli web

# 自定义端口和摄像头
python -m src.cli web --port 9000 --camera 1
```

访问 `http://localhost:8765` 即可在浏览器中查看实时检测画面和统计数据。

### Python API

```python
import cv2
from src.detectors import PoseDetector, SkeletonDrawer

# 初始化检测器
detector = PoseDetector(model_complexity=2)
drawer = SkeletonDrawer()

# 读取图片
image = cv2.imread("pose.jpg")

# 检测姿态
result = detector.detect(image)

# 绘制骨骼
annotated = drawer.draw(image, result)

# 获取关节角度
from src.utils import get_body_angles
landmarks = [lm.__dict__ for lm in result.poses[0].landmarks]
angles = get_body_angles(landmarks)
print(f"左肘角度: {angles['left_elbow']:.1f}°")

# 导出数据
from src.exporters import export_data
export_data([result.to_dict()], "output.json", "json")

detector.release()
```

---

## 💡 设计思路与迭代规划

### 设计理念

- **轻量优先**：最小化依赖，最大化功能
- **模块化架构**：检测器、导出器、工具函数独立解耦
- **开发者友好**：CLI + API 双模式，完善的类型注解

### 技术选型

| 组件 | 技术方案 | 原因 |
|------|----------|------|
| 姿态检测 | MediaPipe Pose | 业界领先的轻量级方案 |
| 图像处理 | OpenCV | 成熟稳定的计算机视觉库 |
| 数值计算 | NumPy | 高性能数组运算 |
| Web面板 | Flask | 轻量级Web框架 |

### 后续迭代

- [ ] 多摄像头3D重建
- [ ] 动作识别分类（跑步/跳跃/坐下等）
- [ ] 实时动作对比（与模板动作对比评分）
- [ ] FBX动画格式导出
- [ ] GPU加速推理

---

## 📦 打包与部署

### 作为库安装

```bash
pip install .
```

### 运行测试

```bash
python -m pytest tests/ -v
```

### Docker部署

```bash
docker build -t motionlens .
docker run -it --device=/dev/video0 motionlens camera
```

---

## 🤝 贡献指南

欢迎贡献！请阅读 [CONTRIBUTING.md](CONTRIBUTING.md) 了解详情。

1. Fork 本仓库
2. 创建功能分支 (`git checkout -b feature/amazing-feature`)
3. 提交更改 (`git commit -m 'feat: add amazing feature'`)
4. 推送分支 (`git push origin feature/amazing-feature`)
5. 创建 Pull Request

---

## 📄 开源协议

本项目基于 [MIT License](LICENSE) 开源。

---

<a id="繁體中文"></a>

## 🎉 專案介紹

**MotionLens** 是一款輕量級的AI驅動動作捕捉與分析引擎，基於MediaPipe實現即時人體姿態估計、骨骼追蹤、手勢辨識、面部關鍵點檢測和動作資料匯出。

### 💡 靈感來源

受GitHub Trending熱門專案 [freemocap](https://github.com/freemocap/freemocap) 啟發，MotionLens致力於打造一個**更輕量、更易用、零重型依賴**的動作捕捉解決方案。

### 🌟 差異化亮點

- **零重型依賴**：僅需 `opencv-python` + `mediapipe` + `numpy`
- **全模態檢測**：同時支援人體姿態、手勢、面部關鍵點檢測
- **多格式匯出**：支援 JSON / CSV / BVH（相容Blender/Maya/Unity）
- **Web視覺化面板**：內建Flask即時儀表板
- **CLI一鍵執行**：豐富的命令列介面

---

## ✨ 核心特性

| 特性 | 描述 |
|------|------|
| 🦴 **骨骼追蹤** | 33個人體關鍵點即時檢測，支援多人追蹤 |
| ✋ **手勢辨識** | 21個手部關鍵點，支援10+種手勢分類 |
| 👤 **面部檢測** | 468個面部關鍵點，頭部姿態/眨眼/張嘴檢測 |
| 📐 **角度計算** | 自動計算關節角度 |
| 📊 **速度估計** | 即時關節運動速度分析 |
| 🎬 **BVH匯出** | 標準BVH骨骼動畫格式 |
| 🌐 **Web面板** | 即時視覺化儀表板 |
| 🖥️ **跨平台** | Windows / macOS / Linux 全平台支援 |

---

## 🚀 快速開始

### 環境需求

- Python 3.8+
- 攝影機（即時模式需要）

### 安裝

```bash
git clone https://github.com/gitstq/MotionLens.git
cd MotionLens
pip install -r requirements.txt
```

### 本地啟動

```bash
# 即時攝影機捕捉
python -m src.cli camera

# 處理影片檔案
python -m src.cli video input.mp4 --export json

# 分析單張圖片
python -m src.cli image photo.jpg

# 啟動Web儀表板
python -m src.cli web --port 8765

# 執行內建演示
python -m src.cli demo --type full
```

---

## 📖 詳細使用指南

### 攝影機模式

```bash
python -m src.cli camera --camera 1 --resolution 1920x1080
python -m src.cli camera --model pose_landmark_lite
python -m src.cli camera --export bvh --output my_motion
```

### 影片處理模式

```bash
python -m src.cli video dance.mp4 --export json
python -m src.cli video long_video.mp4 --skip-frames 5
```

### Python API

```python
import cv2
from src.detectors import PoseDetector, SkeletonDrawer

detector = PoseDetector(model_complexity=2)
drawer = SkeletonDrawer()

image = cv2.imread("pose.jpg")
result = detector.detect(image)
annotated = drawer.draw(image, result)

from src.utils import get_body_angles
landmarks = [lm.__dict__ for lm in result.poses[0].landmarks]
angles = get_body_angles(landmarks)

from src.exporters import export_data
export_data([result.to_dict()], "output.json", "json")

detector.release()
```

---

## 🤝 貢獻指南

歡迎貢獻！請閱讀 [CONTRIBUTING.md](CONTRIBUTING.md)。

## 📄 開源協議

本專案基於 [MIT License](LICENSE) 開源。

---

<a id="english"></a>

## 🎉 Introduction

**MotionLens** is a lightweight AI-powered motion capture and analysis engine built with MediaPipe. It provides real-time human pose estimation, skeleton tracking, gesture recognition, facial landmark detection, and motion data export.

### 💡 Inspiration

Inspired by the trending GitHub project [freemocap](https://github.com/freemocap/freemocap), MotionLens aims to deliver a **lighter, easier-to-use, zero-heavy-dependency** motion capture solution for developers and creators.

### 🌟 Key Differentiators

- **Zero Heavy Dependencies**: Only requires `opencv-python` + `mediapipe` + `numpy`
- **Multi-Modal Detection**: Pose, hands, and face detection in one package
- **Multi-Format Export**: JSON / CSV / BVH (compatible with Blender/Maya/Unity)
- **Web Dashboard**: Built-in Flask real-time visualization panel
- **CLI-First Design**: Rich command-line interface for all use cases

---

## ✨ Core Features

| Feature | Description |
|---------|-------------|
| 🦴 **Skeleton Tracking** | 33 body keypoints real-time detection, multi-person support |
| ✋ **Gesture Recognition** | 21 hand keypoints, 10+ gesture classification |
| 👤 **Face Detection** | 468 facial landmarks, head pose/blink/mouth detection |
| 📐 **Angle Calculation** | Automatic joint angle computation (elbow/knee/shoulder/hip) |
| 📊 **Speed Estimation** | Real-time joint movement speed analysis |
| 🎬 **BVH Export** | Standard BVH skeletal animation format |
| 🌐 **Web Panel** | Real-time visualization dashboard |
| 🖥️ **Cross-Platform** | Windows / macOS / Linux support |

---

## 🚀 Quick Start

### Requirements

- Python 3.8+
- Camera (for real-time mode)

### Installation

```bash
git clone https://github.com/gitstq/MotionLens.git
cd MotionLens
pip install -r requirements.txt
```

### Run

```bash
# Real-time camera capture
python -m src.cli camera

# Process video file
python -m src.cli video input.mp4 --export json

# Analyze single image
python -m src.cli image photo.jpg

# Launch web dashboard
python -m src.cli web --port 8765

# Run built-in demo
python -m src.cli demo --type full
```

---

## 📖 Detailed Usage Guide

### Camera Mode

```bash
# Basic usage
python -m src.cli camera

# Specify camera and resolution
python -m src.cli camera --camera 1 --resolution 1920x1080

# Use lightweight model for better FPS
python -m src.cli camera --model pose_landmark_lite

# Record and export BVH animation
python -m src.cli camera --export bvh --output my_motion
```

### Video Processing

```bash
# Process video and export JSON
python -m src.cli video dance.mp4 --export json

# Process every 5th frame (faster)
python -m src.cli video long_video.mp4 --skip-frames 5
```

### Image Analysis

```bash
python -m src.cli image pose.jpg --export json
```

### Web Dashboard

```bash
python -m src.cli web --port 8765
```

Visit `http://localhost:8765` to view the real-time detection dashboard.

### Python API

```python
import cv2
from src.detectors import PoseDetector, SkeletonDrawer

# Initialize detector
detector = PoseDetector(model_complexity=2)
drawer = SkeletonDrawer()

# Read image
image = cv2.imread("pose.jpg")

# Detect pose
result = detector.detect(image)

# Draw skeleton
annotated = drawer.draw(image, result)

# Get joint angles
from src.utils import get_body_angles
landmarks = [lm.__dict__ for lm in result.poses[0].landmarks]
angles = get_body_angles(landmarks)
print(f"Left elbow angle: {angles['left_elbow']:.1f}°")

# Export data
from src.exporters import export_data
export_data([result.to_dict()], "output.json", "json")

detector.release()
```

---

## 💡 Design Philosophy & Roadmap

### Design Principles

- **Lightweight First**: Minimize dependencies, maximize functionality
- **Modular Architecture**: Detectors, exporters, and utilities are decoupled
- **Developer Friendly**: CLI + API dual mode with comprehensive type hints

### Tech Stack

| Component | Technology | Reason |
|-----------|-----------|--------|
| Pose Detection | MediaPipe Pose | Industry-leading lightweight solution |
| Image Processing | OpenCV | Mature and stable CV library |
| Numerical Computing | NumPy | High-performance array operations |
| Web Panel | Flask | Lightweight web framework |

### Roadmap

- [ ] Multi-camera 3D reconstruction
- [ ] Action recognition (running/jumping/sitting etc.)
- [ ] Real-time motion comparison (score against template)
- [ ] FBX animation format export
- [ ] GPU-accelerated inference

---

## 📦 Packaging & Deployment

### Install as Library

```bash
pip install .
```

### Run Tests

```bash
python -m pytest tests/ -v
```

---

## 🤝 Contributing

Contributions are welcome! Please read [CONTRIBUTING.md](CONTRIBUTING.md) for details.

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/amazing-feature`)
3. Commit your changes (`git commit -m 'feat: add amazing feature'`)
4. Push to the branch (`git push origin feature/amazing-feature`)
5. Create a Pull Request

---

## 📄 License

This project is licensed under the [MIT License](LICENSE).

---

<p align="center">
  Built with ❤️ by <a href="https://github.com/gitstq">MotionLens Team</a>
</p>

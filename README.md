# Real-Time Edge Vision System

## The Challenge
Modern computer vision often relies on isolated, bulky scripts that are difficult to maintain and even harder to deploy on edge hardware. The challenge here was to design a unified, high-performance system capable of simultaneous object detection, spatial tracking, and environment mapping without the overhead of multiple disconnected frameworks.

## Solution
This project provides a complete, modular ecosystem for computer vision. By separating the **Development Engine** (training) from the **Deployment Engine** (inference), the system achieves a professional balance between ease of experimentation and production-ready performance.

## System Architecture

### 1. Development Engine (The Training Hub)
Designed for flexibility, this engine allows you to train models using a single terminal-based interface.
* **`train_node.py`**: A universal training orchestrator for classification tasks. It supports Transfer Learning (VGG16, MobileNet) and custom CNN architectures, automatically adapting to your data’s class count.
* **`train_detector.py`**: A specialized module for object detection. It follows standard industry protocols for YOLO, using configuration files to map complex datasets.
* **`training_modules/`**: Contains the logic for data loading, augmentation, and model assembly, keeping the main training scripts clean and concise.

### 2. Deployment Engine (The Inference Hub)
This is the core of the system, optimized for real-time edge processing.
* **`master_node.py`**: The central orchestrator that manages video feeds and routes data to the appropriate processing modules.
* **`core_modules/`**: A library of decoupled engines, including a universal factory for multi-framework model loading (TensorFlow, PyTorch, Caffe, MxNet), spatial trackers for distance monitoring, and segmentation mappers for environmental analysis.

## Key Technical Features
* **Unified Inference:** The system uses a Factory pattern to load models from disparate frameworks seamlessly, ensuring your deployment code never needs to change when you swap model architectures.
* **Separation of Concerns:** By decoupling the development (training) from the deployment (inference), the system remains lightweight and easy to debug.
* **Automated MLOps:** The structure supports a repeatable lifecycle—train your model, save it to the `/models` directory, and deploy immediately without configuration hurdles.

## Getting Started

### Training
Train models directly from the terminal. The system automatically detects class counts from your directory structure.

```bash
# Train a classification model (e.g., MobileNet)
python train_node.py --dataset ./data --model mobilenet --epochs 20

# Train an object detector (YOLO)
python train_detector.py --data ./data.yaml --epochs 50
# Driver Fatigue Detection System

A real-time driver monitoring system that detects fatigue using computer vision techniques. The system combines a trained YOLOv8 model with MediaPipe-based landmark analysis to achieve both learned detection and robust real-time performance.

---

## Features

* Eye closure detection using Eye Aspect Ratio (EAR)
* Yawn detection using facial landmarks
* Custom-trained YOLOv8 model for facial state detection
* Real-time fatigue alerts (visual + sound)
* Event logging system
* Live status display (NORMAL / ALERT)

---

## Tech Stack

* Python
* OpenCV
* MediaPipe
* YOLOv8 (Ultralytics)
* PyTorch (CUDA)
* NumPy

---

## Dataset

* Dataset: Fatigue Detection Dataset (Roboflow)
* Classes: 4

  * `closed_eye`
  * `open_eye`
  * `closed_mouth`
  * `open_mouth`
* Total Images: ~2600+
* Annotation Format: YOLO

---

## YOLOv8 Model Training

A custom object detection model was trained using **YOLOv8n** architecture.

### Training Setup

* Epochs: 50
* Image Size: 640×640
* Batch Size: 8
* Device: NVIDIA RTX 3050 (CUDA, 4GB VRAM)
* Workers: 0 (optimized for 16GB RAM system)

### Performance Metrics

* Precision: ~0.94 – 0.96
* Recall: ~0.93 – 0.97
* mAP@0.5: ~0.97 – 0.99
* mAP@0.5:0.95: ~0.52 – 0.74

### Class-wise Highlights

* Open Eye

  * Precision: 0.958
  * Recall: 0.976
  * mAP@0.5: 0.989

* Open Mouth

  * Precision: 0.964
  * Recall: 0.966
  * mAP@0.5: 0.982

### Performance

* Inference Speed: ~3.0 ms per image
* Real-time capable with low latency

Trained weights (`best.pt`) and evaluation results are available in the `runs/` directory.

---

## System Design

The system follows a **hybrid approach**:

* **MediaPipe** → reliable real-time facial landmark detection
* **YOLOv8 model** → learned feature-based detection (trained component)

### Why Hybrid?

While the YOLO model achieved high accuracy on the dataset, real-world webcam performance varied due to lighting and scale differences. MediaPipe provides stable landmark tracking, making it suitable for continuous real-time monitoring.

---

## How it Works

* Eye Aspect Ratio (EAR) detects prolonged eye closure
* Mouth distance detects yawning
* Fatigue is triggered if:

  * Eyes remain closed for more than 2 seconds
  * Yawning exceeds threshold within a time window

---

## Project Structure

* `src/app/` → real-time fatigue detection system
* `src/training/` → YOLOv8 training pipeline
* `logs/` → fatigue event logs

---

## Run

```
python src/app/fatigue_system.py
```

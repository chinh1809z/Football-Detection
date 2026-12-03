# ⚽ Football Detection

**Football Player and Ball Detection using YOLO**

## 📌 Introduction

Football Detection is a Computer Vision project focused on detecting football players and the ball in broadcast football footage.

The project leverages deep learning-based object detection techniques to identify and localize objects in football scenes using bounding boxes.

The main detection targets include:

- **Player:** Football players on the pitch.
- **Ball:** The football used during the match.

This project is developed as part of the HUST Project I course, with potential extensions to player tracking and jersey number recognition.

## 🎯 Objectives

- Develop an object detection pipeline for football broadcast footage.
- Detect and localize players and the ball in different match scenes.
- Train and fine-tune a YOLO-based model on football-specific data.
- Evaluate detection performance using standard metrics.
- Explore extensions towards player tracking and jersey number recognition.

## 🛠️ Technologies

| Category | Technologies |
|---|---|
| Programming Language | Python |
| Deep Learning | PyTorch |
| Object Detection | YOLO |
| Computer Vision | OpenCV |
| Data Processing | NumPy, Pandas |
| Evaluation | Precision, Recall, mAP, FPS |
| Development Environment | PyCharm, Jupyter Notebook |

## 📂 Dataset

The project uses **SoccerNet-Tracking** as the primary data source.

The dataset contains football match videos and tracking annotations, including player bounding boxes and identity information.

### Data Preprocessing

The preprocessing pipeline consists of:

1. Extracting frames from football match videos.
2. Sampling representative frames to reduce data redundancy.
3. Converting tracking annotations into YOLO format.
4. Splitting the processed data into training, validation, and test sets.
5. Visualizing annotations to verify bounding box accuracy.

### Dataset Structure

After preprocessing, the dataset is organized as follows:

```text
datasets/
├── raw/
│   ├── SNMOT-001/
│   ├── SNMOT-002/
│   └── ...
│
└── processed/
    ├── images/
    │   ├── train/
    │   ├── val/
    │   └── test/
    │
    └── labels/
        ├── train/
        ├── val/
        └── test/
```

- `raw/`: Original videos and annotations from SoccerNet-Tracking.
- `processed/images/`: Extracted and processed football frames.
- `processed/labels/`: Corresponding annotations in YOLO format.

## 🏗️ Project Structure

```text
football-detection/
│
├── datasets/
│   ├── raw/
│   └── processed/
│       ├── images/
│       │   ├── train/
│       │   ├── val/
│       │   └── test/
│       │
│       └── labels/
│           ├── train/
│           ├── val/
│           └── test/
│
├── runs/
│
├── src/
│   ├── data_preprocessing/
│   ├── train.py
│   ├── evaluate.py
│   └── inference.py
│
├── configs/
│
├── requirements.txt
├── README.md
└── .gitignore
```

## 🚀 Installation

### 1. Clone the repository

```bash
git clone https://github.com/chinh1809z/football-detection.git
cd football-detection
```

### 2. Create a virtual environment

```bash
python -m venv .venv
```

Activate the environment:

**Windows:**

```bash
.venv\Scripts\activate
```

**Linux / macOS:**

```bash
source .venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

## 🧠 Model Training

The project uses a YOLO-based object detection architecture.

After preparing the dataset and configuring the training parameters, run:

```bash
python src/train.py
```

Key training configurations include:

- Model architecture and pretrained weights.
- Input image size.
- Batch size.
- Number of epochs.
- Learning rate.
- Data augmentation strategies.

## 🔍 Inference

Run inference on football images or videos:

```bash
python src/inference.py
```

The model outputs predicted bounding boxes, class labels, and confidence scores for detected objects.

## 📊 Evaluation Metrics

The model is evaluated using the following metrics:

| Metric | Description |
|---|---|
| Precision | Proportion of correct positive predictions |
| Recall | Proportion of actual objects successfully detected |
| mAP@50 | Mean Average Precision at IoU threshold 0.5 |
| mAP@50-95 | Mean Average Precision across IoU thresholds from 0.5 to 0.95 |
| FPS | Number of frames processed per second |

## 🗺️ Development Roadmap

- [x] Define the football detection problem.
- [x] Select SoccerNet-Tracking as the primary data source.
- [ ] Analyze and explore the dataset.
- [ ] Extract and preprocess video frames.
- [ ] Convert annotations into YOLO format.
- [ ] Train and fine-tune the YOLO model.
- [ ] Evaluate model performance.
- [ ] Perform inference on broadcast football footage.
- [ ] Explore player tracking and jersey number recognition.

## 🔮 Future Improvements

- Improve detection accuracy for small and partially occluded players.
- Enhance ball detection under challenging conditions.
- Integrate multi-object tracking to maintain player identities across frames.
- Extend the system to detect and recognize jersey numbers.
- Explore more advanced football video analysis applications.

## 👨‍💻 Author

**Phạm Trung Chính**

Computer Science Student at Hanoi University of Science and Technology (HUST).

- GitHub: [chinh1809z](https://github.com/chinh1809z)
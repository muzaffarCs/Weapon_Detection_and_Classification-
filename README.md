# Weapon Detection and Classification using ResNet50 and YOLOv8

## 📖 Project Overview

This project demonstrates two major Computer Vision tasks applied to weapon detection and classification:

### Part 1: Image Classification (ResNet50)

Classifies an image into one of two categories using Transfer Learning with **ResNet50**:

* **Weapon** (Knife, Gun, Pistol)
* **Non-Weapon** (Smartphone, Wallet, Card, Money)

### Part 2: Object Detection (YOLOv8)

Detects and localizes objects using bounding boxes with **YOLOv8**.

**Supported Classes:**
0.  Knife

1. Pistol/Gun
2. Billete (Money)
3. Smartphone
4. Monedero (Wallet)
5. Tarjeta (Card)

---

## 📊 Dataset

* **Source:** Kaggle Weapon Detection Dataset
* **Format:** Contains images with corresponding XML annotations (Pascal VOC format).

---

## 🛠️ Requirements

This project is designed to be run on **Google Colab** (GPU runtime highly recommended).

**Required Libraries:**

```bash
pip install kaggle
pip install ultralytics
pip install tensorflow
pip install scikit-learn

```

---

## ⚙️ Configuration

To download the dataset directly via the Kaggle API, you need to set up your Kaggle credentials.

Set the following environment variables in your notebook or system:

```python
import os
os.environ['KAGGLE_USERNAME'] = "YOUR_USERNAME"
os.environ['KAGGLE_KEY'] = "YOUR_API_KEY"

```

---

## 🚀 Running Steps

### 1. Dataset Download

Download and extract the dataset using the Kaggle CLI:

```bash
!kaggle datasets download -d ankan1998/weapon-detection-dataset
!unzip weapon-detection-dataset.zip

```

### 2. Dataset Exploration

* Check the folder structure.
* Count the total number of images.
* Count the total number of XML annotation files.

### 3. Classification Dataset Setup

Group the data into two main directories for ResNet50:

* `weapon`: knife, gun, pistol
* `non_weapon`: smartphone, wallet, card, money

### 4. Split Dataset

Split the organized data into three sets:

* **Train:** 70%
* **Validation:** 15%
* **Test:** 15%

### 5. ResNet50 (Classification)

* Apply data augmentation techniques.
* Implement Transfer Learning using a pre-trained ResNet50 model.
* Freeze the base model layers.
* Fine-tune the last 30 layers for this specific task.

### 6. YOLO Conversion (Detection)

Convert the bounding box annotations from **Pascal VOC** format (XML) to **YOLO** format (TXT).

* *YOLO Format:* `class_id center_x center_y width height`

### 7. YOLOv8 Training

Initialize and train the YOLOv8 nano model:

```python
from ultralytics import YOLO

model = YOLO("yolov8n.pt")
model.train(epochs=50, imgsz=640, batch=8)

```

### 8. Validation

Evaluate the trained model on the validation set:

```python
metrics = model.val()

```

### 9. Prediction

Run inference on new images with a confidence threshold:

```python
model.predict(conf=0.25)

```

---

## 📁 Output Files

After training and validation, the following key files will be generated:

* `best.pt` - Best YOLOv8 model weights
* `last.pt` - Last YOLOv8 model weights
* `results.png` - Training metrics and loss graphs
* `confusion_matrix.png` - Model classification performance matrix

---

## 🧠 Learning Outcomes

By completing this project, the following skills and tools were utilized:

* Kaggle API Integration
* Google Colab Environment
* ResNet50 Architecture
* YOLOv8 Architecture
* Object Detection
* Transfer Learning

---

## 👨‍💻 Authors

**Muzaffar Ali** and **Humaira Nadeem** *BS Computer Science*
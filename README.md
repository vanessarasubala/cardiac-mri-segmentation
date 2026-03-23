# 🫀 Cardiac MRI Segmentation using U-Net

## 📌 Overview
This project implements an end-to-end deep learning pipeline for cardiac MRI segmentation, aiming to automatically identify key anatomical structures of the heart:
- Left Ventricle (LV)
- Right Ventricle (RV)
- Myocardium

The model is built using a U-Net architecture and trained on medical imaging data from the ACDC dataset.

---

## 🧠 Key Highlights
- Built a complete medical imaging AI pipeline from raw data to prediction
- Processed 3D MRI volumes into 2D slices
- Implemented U-Net from scratch using PyTorch
- Handled class imbalance using weighted loss
- Evaluated performance using Dice score (medical segmentation metric)
- Validated results through visual inspection of segmentation outputs

---

## 🗂️ Dataset
- ACDC (Automated Cardiac Diagnosis Challenge)
- Cardiac MRI scans with ground-truth segmentation labels
- Includes pixel-wise annotations for LV, RV, and Myocardium

---

## ⚙️ Pipeline

### 1. Data Preprocessing
- Load NIfTI medical images (.nii.gz)
- Convert 3D volumes → 2D slices
- Normalize pixel intensity
- Resize all slices to 256 × 256
- Filter out empty slices

### 2. Dataset Preparation
- Pair image and mask correctly
- Split dataset by patient-level (avoid data leakage)
- Create PyTorch Dataset and DataLoader

### 3. Model
- U-Net architecture:
  - Encoder–decoder structure
  - Skip connections
- Input: [1 × 256 × 256]
- Output: [4 × 256 × 256] (multi-class segmentation)

### 4. Training
- Loss: Weighted CrossEntropyLoss
- Optimizer: Adam

### 5. Evaluation
- Metric: Dice Score
- Evaluated per class (RV, Myocardium, LV)

---

## 📊 Results

| Class        | Dice Score |
|--------------|-----------|
| RV           | 0.50      |
| Myocardium   | 0.37      |
| LV           | 0.69      |
| **Mean Dice**| **0.52**  |

Note: Background class excluded from mean Dice.

---

## 🖼️ Sample Predictions

![Sample 1](outputs/figures/sample_1.png)  
![Sample 2](outputs/figures/sample_2.png)  
![Sample 3](outputs/figures/sample_3.png)

---

## 💡 Challenges & Solutions

Problem: The model initially predicted only background due to strong class imbalance.

Solution:
- Applied weighted cross-entropy loss
- Filtered empty slices
- Verified predictions visually

---

## 🧠 Key Learnings
- Medical segmentation is highly imbalanced
- Dice score is more meaningful than accuracy
- Preprocessing is critical
- Visual validation is essential
- Patient-level split prevents data leakage

---

## 🚀 Future Improvements
- Dice Loss / Hybrid Loss
- 3D segmentation
- nnU-Net benchmarking
- Data augmentation

---

## 🛠️ Tech Stack
- Python
- PyTorch
- SimpleITK
- NumPy
- Matplotlib

---

## 📁 Project Structure

cardiac-segmentation/
│
├── src/
│   ├── dataset.py
│   ├── model.py
│   ├── train.py
│   ├── infer.py
│
├── outputs/
│   ├── checkpoints/
│   ├── figures/
│
├── requirements.txt
└── README.md

---

## 🚀 How to Run

Install dependencies:
pip install -r requirements.txt

Train model:
python src/train.py

Run inference:
python src/infer.py

---

## 👩‍💻 Author
Vanessa Chriszella Rasubala  
MSc Technopreneurship & Innovation — NTU

---

## ⭐ Final Note
This project demonstrates the ability to build a complete medical AI pipeline, from preprocessing to model evaluation, with a strong focus on real-world application.
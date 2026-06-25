# 🧠 Uncertainty-Aware Brain Tumor Segmentation using U-Net

A deep learning framework for **brain tumor segmentation** with **uncertainty estimation** on the **BraTS 2023 dataset**. This project compares multiple uncertainty estimation techniques to improve the reliability and interpretability of medical image segmentation.

---

## 📌 Project Overview

Automatic brain tumor segmentation using deep learning has achieved high accuracy, but predictions alone are insufficient for clinical applications. In medical imaging, it is equally important to know **how confident the model is** in its predictions.

This project develops an **uncertainty-aware segmentation framework** using U-Net and compares three uncertainty estimation techniques:

- Monte Carlo Dropout (MC Dropout)
- Test-Time Augmentation (TTA)
- Deep Ensemble

The framework not only predicts tumor masks but also generates uncertainty maps that highlight regions where the model is less confident.

---

## 🎯 Objectives

- Train a U-Net model for brain tumor segmentation.
- Estimate prediction uncertainty.
- Compare different uncertainty estimation methods.
- Analyze whether uncertainty correlates with segmentation errors.
- Provide visual uncertainty maps for clinical interpretation.
- Develop a simple Streamlit interface for interactive demonstration.

---

## 📂 Dataset

**BraTS 2023 Adult Glioma Dataset**

The dataset contains MRI scans of brain tumor patients with four modalities:

- T1
- T1ce
- T2
- FLAIR

Ground truth annotations include tumor segmentation masks.

For this project:

- MRI volumes are converted into 2D slices.
- Only slices containing tumor are retained.
- Images are resized to **128 × 128**.
- Multi-class masks are converted to binary masks.

---

## 🏗️ Project Structure

```
Uncertainty_aware_Medical_image_segmentation/

│
├── data/
│   ├── raw/
│   └── processed/
│       ├── images/
│       └── masks/
│
├── notebooks/
│   ├── 01_data_visualization.ipynb
│   ├── 03_train_unet.ipynb
│   └── 04_compare_uncertainty_methods.ipynb
│
├── src/
│   ├── preprocess_brats.py
│   ├── dataset.py
│   ├── train.py
│   ├── uncertainty.py
│   └── unet.py
│
├── results/
│   ├── models/
│   ├── figures/
│   └── predictions/
│
├── app.py
├── requirements.txt
└── README.md
```

---

## 🧠 Model Architecture

Baseline segmentation network:

- U-Net
- Encoder-Decoder Architecture
- Skip Connections
- Dice + Binary Cross Entropy Loss
- Adam Optimizer
- Dropout = 0.2

---

## 🔍 Uncertainty Estimation Methods

### 1. Monte Carlo Dropout

- Dropout remains active during inference.
- Multiple forward passes are performed.
- Pixel-wise variance represents uncertainty.

---

### 2. Test-Time Augmentation (TTA)

- Multiple augmented versions of the same image are predicted.
- Predictions are transformed back.
- Variance between predictions measures uncertainty.

---

### 3. Deep Ensemble

- Three independently trained U-Net models.
- Predictions are averaged.
- Variance across models represents uncertainty.

---

## ⚙️ Training Configuration

| Parameter | Value |
|------------|--------|
| Dataset | BraTS 2023 |
| Image Size | 128 × 128 |
| Batch Size | 16 |
| Epochs | 20 |
| Optimizer | Adam |
| Learning Rate | 1e-4 |
| Loss | Dice + BCE |
| GPU | NVIDIA RTX 3060 |

---

## 📊 Segmentation Performance

| Metric | Score |
|----------|--------|
| Dice Score | 0.945 |
| IoU | 0.897 |
| Precision | 0.980 |
| Recall | 0.913 |
| Specificity | 0.999 |
| Accuracy | 0.997 |

---

## 📈 Uncertainty Evaluation

### MC Dropout Results

| Metric | Value |
|----------|----------|
| Mean Uncertainty | 7.76e-05 |
| Maximum Uncertainty | 0.1276 |
| Tumor Uncertainty | 0.00330 |
| Background Uncertainty | 3.31e-05 |
| Tumor / Background Ratio | 99.45 |

---

### Error Detection

| Metric | Value |
|----------|----------|
| Error Uncertainty | 0.0624 |
| Correct Prediction Uncertainty | 0.00033 |
| Error / Correct Ratio | 187.51 |

These results indicate that the model is substantially more uncertain when it makes incorrect predictions.

---

### Average Across Validation Samples

| Metric | Value |
|----------|----------|
| Average Tumor/Background Ratio | 554.66 |
| Standard Deviation | 2100.10 |

---

## 📉 Additional Evaluation

Implemented evaluation techniques include:

- Dice Score
- IoU
- Precision
- Recall
- Specificity
- Accuracy
- Tumor vs Background Uncertainty
- Error vs Correct Uncertainty
- Risk-Coverage Curve
- Error Detection Analysis
- Clinical Triage Simulation
- AUROC for Error Detection

---

## 🖼️ Visualizations

The project generates:

- MRI Input
- Ground Truth
- Predicted Mask
- Overlay Visualization
- Uncertainty Heatmap
- Error Maps
- Comparison Plots
- Risk-Coverage Curves
- AUROC Curves
- Clinical Triage Plots

---

## 💻 Streamlit Demo

The project includes an interactive Streamlit application.

Features:

- Upload or select MRI slice
- Choose uncertainty estimation method
- Display predicted segmentation
- Display uncertainty heatmap
- Overlay prediction on MRI
- Confidence warning
- Quantitative uncertainty metrics

Run:

```bash
streamlit run app.py
```

---

## 📷 Example Pipeline

```
MRI Scan
      │
      ▼
 U-Net Segmentation
      │
      ▼
 Predicted Mask
      │
      ▼
Uncertainty Estimation
      │
      ▼
Heatmap + Confidence Analysis
```

---

## 🚀 Future Work

- Vision Transformer (TransUNet / SwinUNet) comparison
- Multi-class tumor segmentation
- Epistemic vs Aleatoric uncertainty
- Calibration analysis
- Real-time clinical deployment
- Web-based medical imaging interface

---

## 📚 References

1. Ronneberger et al., U-Net: Convolutional Networks for Biomedical Image Segmentation (MICCAI 2015)

2. Gal & Ghahramani, Dropout as a Bayesian Approximation (ICML 2016)

3. Wang et al., Aleatoric and Epistemic Uncertainty in Medical Image Segmentation (MICCAI 2019)

4. BraTS 2023 Challenge Dataset


---

## 📄 License

This project is developed for academic research purposes.
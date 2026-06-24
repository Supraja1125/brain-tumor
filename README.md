# 🧠 Brain Tumor MRI Classification

### MobileNetV2 + SVM Hybrid Model with Grad-CAM Explainability

A lightweight, efficient, and interpretable brain tumor classification system that combines **MobileNetV2** (pretrained deep learning feature extractor) with **SVM** (classical machine learning classifier) and **Grad-CAM** (explainable AI heatmaps) for classifying brain MRI scans into 4 categories.

---

## 📋 Table of Contents

- [Overview](#overview)
- [Architecture](#architecture)
- [Dataset](#dataset)
- [Installation](#installation)
- [Usage](#usage)
- [Pipeline](#pipeline)
- [Results](#results)
- [Explainability (Grad-CAM)](#explainability-grad-cam)
- [Model Comparison](#model-comparison)
- [Project Structure](#project-structure)
- [Base Paper](#base-paper)
- [References](#references)

---

## Overview

This project implements a **hybrid deep learning + machine learning** approach for brain tumor classification from MRI images. Instead of training a deep neural network end-to-end (which requires extensive GPU resources and risks overfitting on small medical datasets), we use:

1. **MobileNetV2** (pretrained on ImageNet, frozen) as a powerful feature extractor
2. **PCA** for dimensionality reduction (1280D → 200D)
3. **SVM with RBF kernel** for robust classification with 5-fold cross-validation
4. **Grad-CAM** heatmaps for model interpretability — crucial for clinical applications

### Key Highlights

| Metric | Value |
|--------|-------|
| **Test Accuracy** | 91.81% |
| **Cross-Validation Accuracy** | 97.62% ± 0.22% |
| **Macro AUC** | 0.9856 |
| **Macro F1-Score** | 91.64% |
| **SVM Training Time** | ~3 minutes |
| **Inference Time** | <1 second per image |

---

## Architecture

```
Input MRI Image (224x224x3)
        │
        ▼
┌─────────────────────────┐
│  MobileNetV2 (Frozen)   │  ← Pretrained on ImageNet (3.4M params)
│  Feature Extractor      │  ← No training required
│  Output: 1280D vector   │
└─────────────────────────┘
        │
        ▼
┌─────────────────────────┐
│  StandardScaler         │  ← Zero mean, unit variance
│  PCA (1280 → 200)       │  ← 76.3% variance retained
└─────────────────────────┘
        │
        ▼
┌─────────────────────────┐
│  SVM (RBF Kernel)       │  ← C=10, gamma='scale'
│  GridSearchCV optimized │  ← 5-fold cross-validation
│  Output: 4 classes      │
└─────────────────────────┘
        │
        ▼
  Glioma | Meningioma | No Tumor | Pituitary
```

### Why This Architecture?

- **MobileNetV2** is lightweight (~3.4M params vs 138M for VGG16) yet highly effective for feature extraction
- **Frozen weights** means no GPU training needed — features are extracted using pretrained ImageNet knowledge
- **SVM** excels at classification in high-dimensional spaces with limited data
- **PCA** reduces computation while retaining discriminative features
- **Grad-CAM** provides visual explanations for predictions — essential for medical AI trust

---

## Dataset

**Brain Tumor MRI Dataset** from [Kaggle](https://www.kaggle.com/datasets/masoudnickparvar/brain-tumor-mri-dataset)

| Split | Images | Per Class |
|-------|--------|-----------|
| Training | 5,712 | ~1,428 each |
| Testing | 1,311 | ~328 each |
| **Total** | **7,023** | — |

### Classes (4 categories):

| Class | Description | Training | Testing |
|-------|-------------|----------|---------|
| 🔴 **Glioma** | Most common primary brain tumor | 1,321 | 300 |
| 🟢 **Meningioma** | Tumor arising from meninges | 1,339 | 306 |
| 🔵 **No Tumor** | Healthy brain MRI | 1,595 | 405 |
| 🟡 **Pituitary** | Tumor of the pituitary gland | 1,457 | 300 |

### Data Splits (after preprocessing):

| Split | Images | Purpose |
|-------|--------|---------|
| Training | 8,960 | Model training (with augmentation) |
| Validation | 1,120 | Hyperparameter tuning |
| Testing | 1,600 | Final evaluation |

### Sample Images

![Sample MRI images from each class](results/sample_images.png)

### Dataset Distribution

![Dataset class distribution](results/dataset_distribution.png)

---

## Installation

### Prerequisites

- Python 3.8+
- pip

### Setup

```bash
# Clone or navigate to the project directory
cd brain_tumor_classification

# Install dependencies
pip install -r requirements.txt
```

### Requirements

```
tensorflow>=2.10
scikit-learn>=1.2
numpy>=1.23
matplotlib>=3.6
seaborn>=0.12
opencv-python>=4.7
joblib>=1.2
Pillow>=9.0
tqdm>=4.64
```

### Dataset Download

1. Download from [Kaggle](https://www.kaggle.com/datasets/masoudnickparvar/brain-tumor-mri-dataset)
2. Extract to `dataset/` folder with this structure:

```
dataset/
├── Training/
│   ├── glioma/
│   ├── meningioma/
│   ├── notumor/
│   └── pituitary/
└── Testing/
    ├── glioma/
    ├── meningioma/
    ├── notumor/
    └── pituitary/
```

---

## Usage

### Run the Full Pipeline

Execute scripts sequentially:

```bash
# Step 1: Preprocess data (resize, augment, split)
python 01_data_preprocessing.py

# Step 2: Extract MobileNetV2 features
python 02_feature_extraction.py

# Step 3: Train SVM with GridSearchCV (~3 min)
python 03_svm_training.py

# Step 4: Comprehensive evaluation & visualization
python 04_evaluation.py

# Step 5: Generate Grad-CAM explainability heatmaps (~25 min)
python 05_gradcam_xai.py

# Step 6: Predict on new images
python 06_predict.py --image path/to/mri.jpg
```

### Predict on New Images

```bash
# Single image prediction
python 06_predict.py --image path/to/brain_mri.jpg

# Batch prediction (entire folder)
python 06_predict.py --dir path/to/mri_folder/

# Without Grad-CAM (faster)
python 06_predict.py --image path/to/brain_mri.jpg --no-gradcam
```

---

## Pipeline

### Step 1: Data Preprocessing (`01_data_preprocessing.py`)
- Loads MRI images from the Kaggle dataset
- Resizes all images to 224×224 pixels
- Applies data augmentation (rotation, flip, brightness) to training set
- Creates stratified train/validation/test split (80/10/10)
- Normalizes pixel values to [0, 1]
- Saves preprocessed arrays as `.npy` files

### Step 2: Feature Extraction (`02_feature_extraction.py`)
- Loads pretrained MobileNetV2 (ImageNet weights, frozen)
- Extracts 1,280-dimensional feature vectors via GlobalAveragePooling2D
- Processes all images through the CNN backbone
- Saves feature arrays for SVM training

### Step 3: SVM Training (`03_svm_training.py`)
- Applies StandardScaler normalization
- Reduces dimensions via PCA (1280 → 200)
- Compares LinearSVC vs RBF SVM with multiple C values
- Selects best model based on validation accuracy
- Performs 5-fold cross-validation for stability check
- Saves trained model, scaler, and PCA transformer

### Step 4: Evaluation (`04_evaluation.py`)
- Generates confusion matrix (raw + normalized)
- Computes per-class precision, recall, F1-score
- Plots ROC curves with AUC scores
- Compares with base paper and literature results
- Saves comprehensive evaluation report

### Step 5: Grad-CAM XAI (`05_gradcam_xai.py`)
- Builds MobileNetV2 + classification head
- Fine-tunes only the head (10 epochs)
- Generates Grad-CAM heatmaps for test images
- Creates visualization grids per class
- Highlights brain regions driving predictions

### Step 6: Prediction (`06_predict.py`)
- Loads trained pipeline (MobileNet → Scaler → PCA → SVM)
- Preprocesses any input MRI image
- Outputs prediction with confidence scores
- Generates visual report with probability bar chart
- Optional Grad-CAM heatmap overlay

---

## Results

### Overall Performance

| Metric | Value |
|--------|-------|
| Training Accuracy | 99.99% |
| Validation Accuracy | 96.96% |
| **Test Accuracy** | **91.81%** |
| Cross-Validation | 97.62% ± 0.22% |
| Macro Precision | 92.33% |
| Macro Recall | 91.81% |
| Macro F1-Score | 91.64% |
| Macro AUC | 0.9856 |

### Per-Class Performance

| Class | Precision | Recall | F1-Score | AUC |
|-------|-----------|--------|----------|-----|
| Glioma | 95.56% | 75.25% | 84.20% | 0.9618 |
| Meningioma | 81.96% | 94.25% | 87.67% | 0.9822 |
| No Tumor | 95.00% | 99.75% | 97.32% | 0.9978 |
| Pituitary | 96.79% | 98.00% | 97.39% | 0.9989 |

### Confusion Matrix

![Confusion Matrix - Raw counts and Normalized](results/confusion_matrix.png)

> The confusion matrix reveals that the main challenge is distinguishing **Glioma from Meningioma** (78 misclassifications). This is a well-known difficulty in brain tumor classification as both tumor types can appear visually similar on MRI scans. **No Tumor** and **Pituitary** classes achieve near-perfect classification.

### Per-Class Metrics

![Per-class precision, recall, and F1-score](results/classification_report.png)

### ROC Curves

![ROC Curves with AUC scores for all classes](results/roc_curves.png)

> All classes achieve AUC > 0.96, with **Pituitary** (0.9989) and **No Tumor** (0.9978) achieving near-perfect discrimination. The macro-average AUC of **0.9856** indicates excellent overall model performance.

### SVM Model Comparison

![Accuracy comparison across training, validation, and test sets](results/accuracy_comparison.png)

### SVM Variant Comparison

![GridSearch results comparing LinearSVC vs RBF SVM](results/gridsearch_results.png)

### PCA Variance Analysis

![PCA cumulative explained variance](results/pca_variance.png)

> PCA reduces the feature dimensionality from 1,280 to 200, retaining 76.3% of the total variance. This provides a 6.4x speedup in SVM training while maintaining strong classification performance.

---

## Explainability (Grad-CAM)

Grad-CAM (Gradient-weighted Class Activation Mapping) provides visual explanations for model predictions by highlighting which brain regions most influenced the classification decision. This is **critical for medical AI**, where clinicians need to understand *why* a model made a particular prediction.

### How Grad-CAM Works

1. Forward pass through MobileNetV2 to get the last convolutional layer activations
2. Compute gradients of the predicted class score with respect to these activations
3. Global average pool the gradients to get importance weights
4. Weight each activation map by its importance and sum
5. Apply ReLU and overlay as a heatmap on the original image

### Grad-CAM Results — All Classes

![Grad-CAM visualization grid for all tumor types](results/gradcam_grid.png)

### Glioma — Grad-CAM Analysis

![Grad-CAM heatmaps for Glioma class](results/gradcam_glioma.png)

> The model correctly focuses on the **irregular, infiltrative tumor mass** commonly seen in gliomas. The heatmap highlights the tumor boundary and surrounding edema regions.

### Meningioma — Grad-CAM Analysis

![Grad-CAM heatmaps for Meningioma class](results/gradcam_meningioma.png)

> For meningiomas, the model focuses on the **well-defined, round tumor mass** typically attached to the dura mater. The activation pattern is more localized compared to gliomas.

### No Tumor — Grad-CAM Analysis

![Grad-CAM heatmaps for No Tumor class](results/gradcam_no_tumor.png)

> In healthy brain scans, the model shows **diffuse, low-intensity activations** across the brain, confirming the absence of any focal abnormality.

### Pituitary — Grad-CAM Analysis

![Grad-CAM heatmaps for Pituitary class](results/gradcam_pituitary.png)

> The model correctly identifies the **pituitary region** (sella turcica area) as the primary focus, consistent with the anatomical location of pituitary tumors.

### Grad-CAM Model Training History

![Training and validation curves for the Grad-CAM classification head](results/gradcam_training_history.png)

---

## Model Comparison

### Comparison with Literature

![Model comparison with base paper and other architectures](results/model_comparison.png)

| Model | Accuracy | Parameters | GPU Required | Explainable |
|-------|----------|------------|-------------|-------------|
| VGG16 (Paper) | 97.0% | 138M | Yes | No |
| ResNet18 (Paper) | 97.2% | 11M | Yes | No |
| DenseNet121 (Paper) | 91.2% | 8M | Yes | No |
| EfficientNet (Paper) | 97.8% | 5.3M | Yes | No |
| MCACNN-SVM (Base Paper) | 96.9% | Custom | Yes | No |
| **MobileNetV2+SVM (Ours)** | **91.81%** | **3.4M** | **No** | **Yes (Grad-CAM)** |

### Advantages of Our Approach

| Feature | Our Model | Base Paper (MCACNN-SVM) |
|---------|-----------|------------------------|
| **Architecture** | MobileNetV2 (pretrained) | Custom multi-scale CNN |
| **Parameters** | ~3.4M (frozen) | Custom (large) |
| **GPU Training** | Not required | Required |
| **Training Time** | ~3 minutes (SVM) | Hours (CNN) |
| **Explainability** | Grad-CAM heatmaps | None |
| **Reproducibility** | High (pretrained weights) | Lower (training variance) |
| **Inference Speed** | <1 second | Slower |
| **Deployment** | Easy (scikit-learn + TF) | Complex |

### Trade-offs

- Our model achieves **~5% lower accuracy** than the base paper, but provides:
  - **Interpretability** through Grad-CAM (critical for clinical adoption)
  - **No GPU required** for training (accessible to more researchers)
  - **Faster training** (3 min vs hours)
  - **Lightweight deployment** (3.4M params frozen + small SVM model)

---

## Project Structure

```
brain_tumor_classification/
│
├── README.md                      # This file
├── requirements.txt               # Python dependencies
│
├── 01_data_preprocessing.py       # Data loading, augmentation, splitting
├── 02_feature_extraction.py       # MobileNetV2 feature extraction
├── 03_svm_training.py             # SVM training with GridSearchCV
├── 04_evaluation.py               # Comprehensive evaluation & plots
├── 05_gradcam_xai.py              # Grad-CAM explainability
├── 06_predict.py                  # Prediction on new images
│
├── dataset/                       # Raw MRI dataset (download separately)
│   ├── Training/
│   │   ├── glioma/
│   │   ├── meningioma/
│   │   ├── notumor/
│   │   └── pituitary/
│   └── Testing/
│       ├── glioma/
│       ├── meningioma/
│       ├── notumor/
│       └── pituitary/
│
├── preprocessed_data/             # Preprocessed numpy arrays
│   ├── X_train.npy, y_train.npy
│   ├── X_val.npy, y_val.npy
│   └── X_test.npy, y_test.npy
│
├── features/                      # Extracted MobileNetV2 features
│   ├── train_features.npy
│   ├── val_features.npy
│   └── test_features.npy
│
├── models/                        # Trained model files
│   ├── svm_model.joblib           # Trained SVM classifier
│   ├── scaler.joblib              # StandardScaler
│   ├── pca.joblib                 # PCA transformer
│   ├── gradcam_model.keras        # Grad-CAM compatible model
│   └── model_info.npy             # Training metadata
│
├── results/                       # Evaluation outputs
│   ├── confusion_matrix.png
│   ├── classification_report.png
│   ├── roc_curves.png
│   ├── model_comparison.png
│   ├── accuracy_comparison.png
│   ├── gridsearch_results.png
│   ├── pca_variance.png
│   ├── gradcam_grid.png
│   ├── gradcam_glioma.png
│   ├── gradcam_meningioma.png
│   ├── gradcam_no_tumor.png
│   ├── gradcam_pituitary.png
│   ├── gradcam_training_history.png
│   ├── dataset_distribution.png
│   ├── sample_images.png
│   └── evaluation_report.txt
│
└── predictions/                   # Prediction reports for new images
    └── prediction_*.png
```

---

## Base Paper

**Title:** *Brain Tumor Classification Based on Multi-scale CNN and Attention with SVM*  
**Authors:** Ke et al. (2026)  
**Method:** MCACNN-SVM — Custom multi-scale CNN with SENet attention modules + SVM classifier  
**Accuracy:** 96.9% on the same dataset  
**Dataset:** Brain Tumor MRI Dataset (Kaggle) — 7,023 images, 4 classes

### Key Differences from Base Paper

| Aspect | Base Paper (MCACNN-SVM) | Our Approach |
|--------|------------------------|--------------|
| CNN | Custom multi-scale architecture | MobileNetV2 (pretrained, frozen) |
| Attention | SENet channel attention | Not needed (pretrained features) |
| Training | End-to-end CNN + SVM | Feature extraction only |
| SVM Input | Custom CNN features | 1280D MobileNet features → PCA 200D |
| Hyperparameters | Manual selection | GridSearchCV with 5-fold CV |
| Explainability | None | Grad-CAM heatmaps |
| Anti-overfitting | Dropout | PCA + Cross-validation + separate val set |

---

## Technical Details

### SVM Configuration

```
Best Model: RBF SVM
├── C: 10
├── Kernel: RBF (Radial Basis Function)
├── Gamma: scale (1 / (n_features * var))
├── Probability: True (Platt scaling)
└── Random State: 42
```

### PCA Configuration

```
PCA Dimensionality Reduction
├── Input: 1280 features (MobileNetV2 output)
├── Output: 200 principal components
├── Variance Retained: 76.3%
└── Speedup: ~6.4x faster SVM training
```

### Data Augmentation

```
Training Augmentation:
├── Horizontal Flip: 50% probability
├── Rotation: ±15 degrees
├── Brightness Adjustment: ±10%
└── Applied to: Training set only
```

---

## Reproducing Results

```bash
# Full pipeline execution
python 01_data_preprocessing.py    # ~2 min
python 02_feature_extraction.py    # ~5 min
python 03_svm_training.py          # ~3 min
python 04_evaluation.py            # ~1 min
python 05_gradcam_xai.py           # ~25 min
```

**Total time:** ~36 minutes (CPU only, no GPU required)

---

## Prediction Example

```bash
python 06_predict.py --image dataset/Testing/pituitary/Te-pi_100.jpg
```

Output:
```
Prediction: Pituitary
Confidence: 99.7%
All probabilities:
  Pituitary      :  99.70% <--
  Meningioma     :   0.16%
  Glioma         :   0.10%
  No Tumor       :   0.04%
```

---

## References

1. **MobileNetV2:** Sandler, M., et al. "MobileNetV2: Inverted Residuals and Linear Bottlenecks." CVPR 2018.
2. **Grad-CAM:** Selvaraju, R.R., et al. "Grad-CAM: Visual Explanations from Deep Networks via Gradient-based Localization." ICCV 2017.
3. **SVM:** Cortes, C., Vapnik, V. "Support-Vector Networks." Machine Learning, 1995.
4. **Dataset:** Nickparvar, M. "Brain Tumor MRI Dataset." Kaggle, 2021. [Link](https://www.kaggle.com/datasets/masoudnickparvar/brain-tumor-mri-dataset)
5. **Base Paper:** Ke et al. "Brain Tumor Classification Based on Multi-scale CNN and Attention with SVM." 2026.

---

## License

This project is for academic and research purposes only. The dataset is available under its original Kaggle license.

---

<p align="center">
  <b>Built with MobileNetV2 + SVM + Grad-CAM</b><br>
  <i>Lightweight | Efficient | Interpretable</i>
</p>

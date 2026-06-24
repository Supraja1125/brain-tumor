"""
=============================================================================
Quick Results Viewer — Brain Tumor MRI Classification
=============================================================================
This script SKIPS the entire pipeline (Steps 01-05) and directly loads:
  - Saved SVM model, Scaler, PCA        (from models/)
  - Pre-extracted features & labels      (from features/)
  - Saved evaluation report              (from results/)

It displays ALL results in the terminal in seconds — no retraining needed!

Usage:
    python show_results.py                    # Show all saved results
    python show_results.py --predict image.jpg  # Quick predict on a new image
    python show_results.py --predict-dir external_test_images/  # Predict folder
=============================================================================
"""

import os
import sys
import io
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
import argparse
import numpy as np
import joblib
import warnings
warnings.filterwarnings('ignore')

from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    classification_report, confusion_matrix
)

# ========================= CONFIGURATION =========================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR = os.path.join(BASE_DIR, "models")
FEATURES_DIR = os.path.join(BASE_DIR, "features")
RESULTS_DIR = os.path.join(BASE_DIR, "results")
PREDICTIONS_DIR = os.path.join(BASE_DIR, "predictions")

CLASS_NAMES = ['Glioma', 'Meningioma', 'No Tumor', 'Pituitary']
IMG_SIZE = 224


# ========================= DISPLAY FUNCTIONS =========================

def show_saved_report():
    """Display the saved evaluation report directly from file."""
    report_path = os.path.join(RESULTS_DIR, 'evaluation_report.txt')
    if os.path.exists(report_path):
        print("\n")
        with open(report_path, 'r', encoding='utf-8') as f:
            print(f.read())
        return True
    return False


def show_results_from_features():
    """Load saved models + features and compute results instantly."""
    
    print("\n" + "=" * 65)
    print("  BRAIN TUMOR MRI CLASSIFICATION - QUICK RESULTS")
    print("  Loading saved models & pre-extracted features (NO retraining)")
    print("=" * 65)

    # --- Load saved models ---
    print("\n[1/3] Loading saved models...")
    try:
        svm_model = joblib.load(os.path.join(MODELS_DIR, 'svm_model.joblib'))
        scaler = joblib.load(os.path.join(MODELS_DIR, 'scaler.joblib'))
        pca = joblib.load(os.path.join(MODELS_DIR, 'pca.joblib'))
        print("  [OK] SVM model loaded")
        print("  [OK] Scaler loaded")
        print("  [OK] PCA loaded")
    except FileNotFoundError as e:
        print(f"  [FAIL] Model not found: {e}")
        print("  You need to run the pipeline at least once first (Steps 01-03).")
        sys.exit(1)

    # --- Load pre-extracted features ---
    print("\n[2/3] Loading pre-extracted features...")
    try:
        X_train = np.load(os.path.join(FEATURES_DIR, 'train_features.npy'))
        y_train = np.load(os.path.join(FEATURES_DIR, 'train_labels.npy'))
        X_val = np.load(os.path.join(FEATURES_DIR, 'val_features.npy'))
        y_val = np.load(os.path.join(FEATURES_DIR, 'val_labels.npy'))
        X_test = np.load(os.path.join(FEATURES_DIR, 'test_features.npy'))
        y_test = np.load(os.path.join(FEATURES_DIR, 'test_labels.npy'))
        print(f"  [OK] Train features: {X_train.shape}")
        print(f"  [OK] Val features:   {X_val.shape}")
        print(f"  [OK] Test features:  {X_test.shape}")
    except FileNotFoundError as e:
        print(f"  [FAIL] Features not found: {e}")
        print("  You need to run 02_feature_extraction.py at least once first.")
        sys.exit(1)

    # --- Compute predictions (instant — just SVM inference) ---
    print("\n[3/3] Running SVM predictions (instant)...")
    X_train_pca = pca.transform(scaler.transform(X_train))
    X_val_pca = pca.transform(scaler.transform(X_val))
    X_test_pca = pca.transform(scaler.transform(X_test))

    y_train_pred = svm_model.predict(X_train_pca)
    y_val_pred = svm_model.predict(X_val_pca)
    y_test_pred = svm_model.predict(X_test_pca)

    train_acc = accuracy_score(y_train, y_train_pred)
    val_acc = accuracy_score(y_val, y_val_pred)
    test_acc = accuracy_score(y_test, y_test_pred)

    # ========================= DISPLAY RESULTS =========================

    print("\n" + "=" * 65)
    print("  RESULTS")
    print("=" * 65)

    # --- Accuracy Summary ---
    print("\n  +-------------------------------+-----------+")
    print("  | Metric                        |   Value   |")
    print("  +-------------------------------+-----------+")
    print(f"  | Training Accuracy             | {train_acc*100:>8.2f}% |")
    print(f"  | Validation Accuracy           | {val_acc*100:>8.2f}% |")
    print(f"  | Test Accuracy                 | {test_acc*100:>8.2f}% |")
    print("  +-------------------------------+-----------+")

    # --- Macro/Micro/Weighted Metrics ---
    for avg_type in ['macro', 'micro', 'weighted']:
        p = precision_score(y_test, y_test_pred, average=avg_type) * 100
        r = recall_score(y_test, y_test_pred, average=avg_type) * 100
        f = f1_score(y_test, y_test_pred, average=avg_type) * 100
        print(f"  | Precision ({avg_type:>8})         | {p:>8.2f}% |")
        print(f"  | Recall ({avg_type:>8})            | {r:>8.2f}% |")
        print(f"  | F1-Score ({avg_type:>8})          | {f:>8.2f}% |")
        print("  +-------------------------------+-----------+")

    # --- Detailed Classification Report ---
    print("\n  DETAILED CLASSIFICATION REPORT:")
    print("  " + "-" * 60)
    report = classification_report(y_test, y_test_pred, target_names=CLASS_NAMES, digits=4)
    for line in report.split('\n'):
        print(f"  {line}")

    # --- Confusion Matrix ---
    cm = confusion_matrix(y_test, y_test_pred)
    print("\n  CONFUSION MATRIX:")
    print("  " + "-" * 60)
    
    # Header
    header = "  {:>15}".format("")
    for name in CLASS_NAMES:
        header += f"  {name[:6]:>8}"
    print(header)
    print("  " + " " * 15 + "  " + "-" * (8 * len(CLASS_NAMES) + 2 * (len(CLASS_NAMES) - 1)))
    
    for i, name in enumerate(CLASS_NAMES):
        row = f"  {name:>15}"
        for j in range(len(CLASS_NAMES)):
            if i == j:
                row += f"  {cm[i][j]:>7}*"  # Mark diagonal (correct predictions)
            else:
                row += f"  {cm[i][j]:>8}"
        # Add row accuracy
        row_acc = cm[i][i] / cm[i].sum() * 100
        row += f"   ({row_acc:.1f}%)"
        print(row)

    print(f"\n  (* = correct predictions along diagonal)")

    # --- Per-class summary ---
    print("\n  PER-CLASS PERFORMANCE:")
    print("  " + "-" * 60)
    print(f"  {'Class':>15}  {'Precision':>10}  {'Recall':>10}  {'F1-Score':>10}  {'Support':>8}")
    print("  " + "-" * 60)
    
    p_per = precision_score(y_test, y_test_pred, average=None)
    r_per = recall_score(y_test, y_test_pred, average=None)
    f_per = f1_score(y_test, y_test_pred, average=None)
    
    for i, name in enumerate(CLASS_NAMES):
        support = int(np.sum(y_test == i))
        print(f"  {name:>15}  {p_per[i]*100:>9.2f}%  {r_per[i]*100:>9.2f}%  {f_per[i]*100:>9.2f}%  {support:>8}")

    # --- Dataset Info ---
    print("\n  DATASET SPLIT:")
    print("  " + "-" * 40)
    print(f"  Training images:    {len(y_train):>6}")
    print(f"  Validation images:  {len(y_val):>6}")
    print(f"  Test images:        {len(y_test):>6}")
    print(f"  Total images:       {len(y_train) + len(y_val) + len(y_test):>6}")
    print(f"  Number of classes:  {len(CLASS_NAMES):>6}")

    # --- Model Info ---
    print("\n  MODEL PIPELINE:")
    print("  " + "-" * 40)
    print(f"  Feature Extractor:  MobileNetV2 (ImageNet)")
    print(f"  Feature Dimension:  1280 -> PCA -> {pca.n_components_}")
    print(f"  Classifier:         SVM (kernel={svm_model.kernel}, C={svm_model.C})")

    # --- Saved visualizations ---
    print("\n  SAVED VISUALIZATION FILES:")
    print("  " + "-" * 40)
    result_files = [
        'confusion_matrix.png', 'classification_report.png',
        'roc_curves.png', 'model_comparison.png',
        'accuracy_comparison.png', 'gradcam_grid.png',
        'sample_images.png', 'pca_variance.png',
        'dataset_distribution.png'
    ]
    for f in result_files:
        fpath = os.path.join(RESULTS_DIR, f)
        if os.path.exists(fpath):
            size_kb = os.path.getsize(fpath) / 1024
            print(f"  [OK] results/{f} ({size_kb:.0f} KB)")

    # --- Prediction reports ---
    if os.path.exists(PREDICTIONS_DIR):
        pred_files = [f for f in os.listdir(PREDICTIONS_DIR) if f.endswith('.png')]
        if pred_files:
            print(f"\n  PREDICTION REPORTS ({len(pred_files)} files):")
            print("  " + "-" * 40)
            for f in sorted(pred_files):
                print(f"  [OK] predictions/{f}")

    print("\n" + "=" * 65)
    print("  DONE! All results displayed from saved models.")
    print("  No retraining was needed.")
    print("=" * 65 + "\n")


def quick_predict(image_paths):
    """Predict on new images using saved models only."""
    
    print("\n" + "=" * 65)
    print("  QUICK PREDICTION — Using Saved Models")
    print("=" * 65)

    # Load saved models
    print("\n[1/3] Loading saved models...")
    try:
        svm_model = joblib.load(os.path.join(MODELS_DIR, 'svm_model.joblib'))
        scaler = joblib.load(os.path.join(MODELS_DIR, 'scaler.joblib'))
        pca = joblib.load(os.path.join(MODELS_DIR, 'pca.joblib'))
        print("  [OK] SVM + Scaler + PCA loaded")
    except FileNotFoundError as e:
        print(f"  [FAIL] {e}")
        sys.exit(1)

    # Load MobileNetV2 for feature extraction (lightweight, no training)
    print("\n[2/3] Loading MobileNetV2 feature extractor...")
    os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'
    import tensorflow as tf
    from tensorflow.keras.applications import MobileNetV2  # type: ignore
    from tensorflow.keras.applications.mobilenet_v2 import preprocess_input  # type: ignore
    from tensorflow.keras.models import Model  # type: ignore
    from tensorflow.keras.layers import GlobalAveragePooling2D  # type: ignore
    import cv2

    base_model = MobileNetV2(weights='imagenet', include_top=False, input_shape=(IMG_SIZE, IMG_SIZE, 3))
    for layer in base_model.layers:
        layer.trainable = False
    x = GlobalAveragePooling2D()(base_model.output)
    feature_extractor = Model(inputs=base_model.input, outputs=x)
    print("  [OK] MobileNetV2 ready")

    # Process images
    print(f"\n[3/3] Predicting {len(image_paths)} image(s)...")
    print("\n  " + "-" * 60)

    for i, img_path in enumerate(image_paths):
        if not os.path.exists(img_path):
            print(f"\n  [{i+1}] SKIPPED — File not found: {img_path}")
            continue

        img = cv2.imread(img_path)
        if img is None:
            print(f"\n  [{i+1}] SKIPPED — Cannot read: {img_path}")
            continue

        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img_resized = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
        img_preprocessed = preprocess_input(img_resized.astype(np.float32))
        img_batch = np.expand_dims(img_preprocessed, axis=0)

        # Extract features -> Scale -> PCA -> SVM
        features = feature_extractor.predict(img_batch, verbose=0)
        features_pca = pca.transform(scaler.transform(features))
        pred_class = svm_model.predict(features_pca)[0]
        pred_proba = svm_model.predict_proba(features_pca)[0]

        print(f"\n  [{i+1}/{len(image_paths)}] {os.path.basename(img_path)}")
        print(f"     Prediction:  {CLASS_NAMES[pred_class]}")
        print(f"     Confidence:  {pred_proba[pred_class]*100:.1f}%")
        print(f"     All probabilities:")
        sorted_probs = sorted(
            [(CLASS_NAMES[j], pred_proba[j]) for j in range(len(CLASS_NAMES))],
            key=lambda x: -x[1]
        )
        for cls, prob in sorted_probs:
            marker = " <--" if cls == CLASS_NAMES[pred_class] else ""
            print(f"       {cls:15s}: {prob*100:6.2f}%{marker}")

    print("\n" + "=" * 65)
    print("  PREDICTION COMPLETE!")
    print("=" * 65 + "\n")


# ========================= MAIN =========================

def main():
    parser = argparse.ArgumentParser(
        description='Quick Results Viewer — No retraining needed!',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python show_results.py                             # Show all saved results
  python show_results.py --predict image.jpg         # Predict single image
  python show_results.py --predict-dir test_folder/  # Predict folder of images
  python show_results.py --report                    # Show saved report file only
        """
    )
    parser.add_argument('--predict', type=str, help='Path to a single image for quick prediction')
    parser.add_argument('--predict-dir', type=str, help='Path to a directory of images for prediction')
    parser.add_argument('--report', action='store_true', help='Show only the saved evaluation report text file')

    args = parser.parse_args()

    # Mode 1: Show saved report only
    if args.report:
        if not show_saved_report():
            print("[!] No saved report found. Run with no args to compute from features.")
        return

    # Mode 2: Quick prediction on new image(s)
    if args.predict or args.predict_dir:
        image_paths = []
        if args.predict:
            image_paths.append(args.predict)
        if args.predict_dir:
            if not os.path.exists(args.predict_dir):
                print(f"[!] Directory not found: {args.predict_dir}")
                sys.exit(1)
            valid_exts = {'.jpg', '.jpeg', '.png', '.bmp', '.tif', '.tiff'}
            for f in sorted(os.listdir(args.predict_dir)):
                if os.path.splitext(f)[1].lower() in valid_exts:
                    image_paths.append(os.path.join(args.predict_dir, f))
        
        if not image_paths:
            print("[!] No valid images found.")
            sys.exit(1)
        
        quick_predict(image_paths)
        return

    # Mode 3 (default): Show all results from saved models + features
    show_results_from_features()


if __name__ == "__main__":
    main()

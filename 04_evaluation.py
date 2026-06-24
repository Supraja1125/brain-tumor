"""
=============================================================================
Step 4: Comprehensive Evaluation & Visualization
=============================================================================
Brain Tumor MRI Classification Project
- Generates confusion matrix (raw + normalized)
- Creates per-class precision/recall/F1 bar charts
- Plots ROC curves (one-vs-rest) with AUC scores
- Compares with base paper results
- Saves detailed evaluation report
=============================================================================
"""

import os
import sys
import io
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
import numpy as np
import joblib
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')
import seaborn as sns
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    classification_report, confusion_matrix, roc_curve, auc
)
from sklearn.preprocessing import label_binarize
import warnings
warnings.filterwarnings('ignore')

# ========================= CONFIGURATION =========================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
FEATURES_DIR = os.path.join(BASE_DIR, "features")
MODELS_DIR = os.path.join(BASE_DIR, "models")
RESULTS_DIR = os.path.join(BASE_DIR, "results")

CLASS_NAMES = ['Glioma', 'Meningioma', 'No Tumor', 'Pituitary']
N_CLASSES = len(CLASS_NAMES)

# ========================= MAIN PIPELINE =========================

def main():
    print("\n" + "="*60)
    print("  BRAIN TUMOR MRI - COMPREHENSIVE EVALUATION")
    print("  MobileNetV2 + SVM Hybrid Model")
    print("="*60)
    
    os.makedirs(RESULTS_DIR, exist_ok=True)
    
    # Step 1: Load model, scaler, PCA, and features
    print("\n[...] Loading model and data...")
    
    try:
        svm_model = joblib.load(os.path.join(MODELS_DIR, 'svm_model.joblib'))
        scaler = joblib.load(os.path.join(MODELS_DIR, 'scaler.joblib'))
        pca = joblib.load(os.path.join(MODELS_DIR, 'pca.joblib'))
    except FileNotFoundError as e:
        print(f"[✗] Model files not found: {e}")
        print("    Run 03_svm_training.py first!")
        sys.exit(1)
    
    X_test = np.load(os.path.join(FEATURES_DIR, 'test_features.npy'))
    y_test = np.load(os.path.join(FEATURES_DIR, 'test_labels.npy'))
    X_train = np.load(os.path.join(FEATURES_DIR, 'train_features.npy'))
    y_train = np.load(os.path.join(FEATURES_DIR, 'train_labels.npy'))
    X_val = np.load(os.path.join(FEATURES_DIR, 'val_features.npy'))
    y_val = np.load(os.path.join(FEATURES_DIR, 'val_labels.npy'))
    
    # Scale + PCA transform features
    X_test_scaled = pca.transform(scaler.transform(X_test))
    X_train_scaled = pca.transform(scaler.transform(X_train))
    X_val_scaled = pca.transform(scaler.transform(X_val))
    
    print(f"[✓] Model and data loaded successfully")
    print(f"    Feature pipeline: {X_test.shape[1]}D -> Scale -> PCA({X_test_scaled.shape[1]}D) -> SVM")
    
    # Step 2: Generate predictions
    print("\n[...] Generating predictions...")
    y_pred = svm_model.predict(X_test_scaled)
    y_pred_proba = svm_model.predict_proba(X_test_scaled)
    
    train_pred = svm_model.predict(X_train_scaled)
    val_pred = svm_model.predict(X_val_scaled)
    
    # Step 3: Compute metrics
    print("\n" + "-"*40)
    print("  CLASSIFICATION METRICS")
    print("-"*40)
    
    test_acc = accuracy_score(y_test, y_pred)
    train_acc = accuracy_score(y_train, train_pred)
    val_acc = accuracy_score(y_val, val_pred)
    
    precision_macro = precision_score(y_test, y_pred, average='macro')
    recall_macro = recall_score(y_test, y_pred, average='macro')
    f1_macro = f1_score(y_test, y_pred, average='macro')
    
    precision_micro = precision_score(y_test, y_pred, average='micro')
    recall_micro = recall_score(y_test, y_pred, average='micro')
    f1_micro = f1_score(y_test, y_pred, average='micro')
    
    precision_weighted = precision_score(y_test, y_pred, average='weighted')
    recall_weighted = recall_score(y_test, y_pred, average='weighted')
    f1_weighted = f1_score(y_test, y_pred, average='weighted')
    
    print(f"\n  Overall Metrics:")
    print(f"  {'Metric':<25} {'Value':>10}")
    print(f"  {'-'*35}")
    print(f"  {'Train Accuracy':<25} {train_acc*100:>9.2f}%")
    print(f"  {'Validation Accuracy':<25} {val_acc*100:>9.2f}%")
    print(f"  {'Test Accuracy':<25} {test_acc*100:>9.2f}%")
    print(f"  {'-'*35}")
    print(f"  {'Precision (macro)':<25} {precision_macro*100:>9.2f}%")
    print(f"  {'Recall (macro)':<25} {recall_macro*100:>9.2f}%")
    print(f"  {'F1-Score (macro)':<25} {f1_macro*100:>9.2f}%")
    print(f"  {'-'*35}")
    print(f"  {'Precision (micro)':<25} {precision_micro*100:>9.2f}%")
    print(f"  {'Recall (micro)':<25} {recall_micro*100:>9.2f}%")
    print(f"  {'F1-Score (micro)':<25} {f1_micro*100:>9.2f}%")
    print(f"  {'-'*35}")
    print(f"  {'Precision (weighted)':<25} {precision_weighted*100:>9.2f}%")
    print(f"  {'Recall (weighted)':<25} {recall_weighted*100:>9.2f}%")
    print(f"  {'F1-Score (weighted)':<25} {f1_weighted*100:>9.2f}%")
    
    # Detailed per-class report
    print(f"\n  Detailed Classification Report:")
    print("-"*60)
    report = classification_report(y_test, y_pred, target_names=CLASS_NAMES, digits=4)
    print(report)
    
    # Step 4: Confusion Matrix
    print("\n" + "-"*40)
    print("  Generating Confusion Matrix")
    print("-"*40)
    
    cm = confusion_matrix(y_test, y_pred)
    cm_normalized = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
    
    fig, axes = plt.subplots(1, 2, figsize=(18, 7))
    
    # Raw confusion matrix
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=CLASS_NAMES, yticklabels=CLASS_NAMES,
                ax=axes[0], linewidths=1, linecolor='white',
                annot_kws={'size': 14, 'fontweight': 'bold'})
    axes[0].set_title('Confusion Matrix (Counts)', fontsize=14, fontweight='bold', pad=15)
    axes[0].set_xlabel('Predicted Label', fontsize=12)
    axes[0].set_ylabel('True Label', fontsize=12)
    
    # Normalized confusion matrix
    sns.heatmap(cm_normalized, annot=True, fmt='.3f', cmap='RdYlGn', 
                xticklabels=CLASS_NAMES, yticklabels=CLASS_NAMES,
                ax=axes[1], linewidths=1, linecolor='white', vmin=0, vmax=1,
                annot_kws={'size': 14, 'fontweight': 'bold'})
    axes[1].set_title('Confusion Matrix (Normalized)', fontsize=14, fontweight='bold', pad=15)
    axes[1].set_xlabel('Predicted Label', fontsize=12)
    axes[1].set_ylabel('True Label', fontsize=12)
    
    plt.suptitle(f'MobileNetV2 + SVM - Test Accuracy: {test_acc*100:.2f}%',
                 fontsize=16, fontweight='bold', y=1.02)
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, 'confusion_matrix.png'), dpi=200, bbox_inches='tight')
    plt.close()
    print(f"[✓] Confusion matrix saved to results/confusion_matrix.png")
    
    # Step 5: Per-class metrics bar chart
    print("\n" + "-"*40)
    print("  Generating Per-Class Metrics Chart")
    print("-"*40)
    
    precision_per_class = precision_score(y_test, y_pred, average=None)
    recall_per_class = recall_score(y_test, y_pred, average=None)
    f1_per_class = f1_score(y_test, y_pred, average=None)
    
    fig, ax = plt.subplots(figsize=(12, 6))
    
    x = np.arange(len(CLASS_NAMES))
    width = 0.25
    
    bars1 = ax.bar(x - width, precision_per_class * 100, width, label='Precision',
                   color='#FF6B6B', edgecolor='white', linewidth=1)
    bars2 = ax.bar(x, recall_per_class * 100, width, label='Recall',
                   color='#4ECDC4', edgecolor='white', linewidth=1)
    bars3 = ax.bar(x + width, f1_per_class * 100, width, label='F1-Score',
                   color='#45B7D1', edgecolor='white', linewidth=1)
    
    # Add value labels
    for bars in [bars1, bars2, bars3]:
        for bar in bars:
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height + 0.3,
                    f'{height:.1f}%', ha='center', va='bottom', fontsize=9, fontweight='bold')
    
    ax.set_xlabel('Tumor Type', fontsize=12)
    ax.set_ylabel('Score (%)', fontsize=12)
    ax.set_title('Per-Class Classification Metrics', fontsize=14, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels(CLASS_NAMES, fontsize=11)
    ax.legend(fontsize=11, loc='lower right')
    ax.set_ylim(0, 108)
    ax.grid(axis='y', alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, 'classification_report.png'), dpi=150, bbox_inches='tight')
    plt.close()
    print(f"[✓] Classification report chart saved to results/classification_report.png")
    
    # Step 6: ROC Curves
    print("\n" + "-"*40)
    print("  Generating ROC Curves")
    print("-"*40)
    
    y_test_bin = label_binarize(y_test, classes=list(range(N_CLASSES)))
    
    fig, ax = plt.subplots(figsize=(10, 8))
    
    colors_roc = ['#FF6B6B', '#4ECDC4', '#45B7D1', '#96CEB4']
    
    # Per-class ROC curves
    fpr = dict()
    tpr = dict()
    roc_auc = dict()
    
    for i in range(N_CLASSES):
        fpr[i], tpr[i], _ = roc_curve(y_test_bin[:, i], y_pred_proba[:, i])
        roc_auc[i] = auc(fpr[i], tpr[i])
        ax.plot(fpr[i], tpr[i], color=colors_roc[i], lw=2.5,
                label=f'{CLASS_NAMES[i]} (AUC = {roc_auc[i]:.4f})')
    
    # Micro-average ROC
    fpr_micro, tpr_micro, _ = roc_curve(y_test_bin.ravel(), y_pred_proba.ravel())
    roc_auc_micro = auc(fpr_micro, tpr_micro)
    ax.plot(fpr_micro, tpr_micro, color='navy', lw=2, linestyle='--',
            label=f'Micro-average (AUC = {roc_auc_micro:.4f})')
    
    # Macro-average ROC
    all_fpr = np.unique(np.concatenate([fpr[i] for i in range(N_CLASSES)]))
    mean_tpr = np.zeros_like(all_fpr)
    for i in range(N_CLASSES):
        mean_tpr += np.interp(all_fpr, fpr[i], tpr[i])
    mean_tpr /= N_CLASSES
    roc_auc_macro = auc(all_fpr, mean_tpr)
    ax.plot(all_fpr, mean_tpr, color='darkorange', lw=2, linestyle='--',
            label=f'Macro-average (AUC = {roc_auc_macro:.4f})')
    
    # Random classifier line
    ax.plot([0, 1], [0, 1], 'k--', lw=1, alpha=0.5, label='Random Classifier')
    
    ax.set_xlabel('False Positive Rate', fontsize=12)
    ax.set_ylabel('True Positive Rate', fontsize=12)
    ax.set_title('ROC Curves - MobileNetV2 + SVM Brain Tumor Classification', fontsize=14, fontweight='bold')
    ax.legend(loc='lower right', fontsize=10)
    ax.set_xlim([0.0, 1.0])
    ax.set_ylim([0.0, 1.05])
    ax.grid(alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, 'roc_curves.png'), dpi=200, bbox_inches='tight')
    plt.close()
    print(f"[✓] ROC curves saved to results/roc_curves.png")
    
    # Print AUC summary
    print(f"\n  AUC Scores:")
    for i in range(N_CLASSES):
        print(f"    {CLASS_NAMES[i]:<15}: {roc_auc[i]:.4f}")
    print(f"    {'Micro-avg':<15}: {roc_auc_micro:.4f}")
    print(f"    {'Macro-avg':<15}: {roc_auc_macro:.4f}")
    
    # Step 7: Model Comparison with Base Paper
    print("\n" + "-"*40)
    print("  MODEL COMPARISON")
    print("-"*40)
    
    fig, ax = plt.subplots(figsize=(12, 6))
    
    comparison_data = {
        'Model': ['VGG16\n(Paper)', 'ResNet18\n(Paper)', 'DenseNet121\n(Paper)', 
                   'EfficientNet\n(Paper)', 'MCACNN-SVM\n(Base Paper)', 'MobileNetV2+SVM\n(Ours)'],
        'Accuracy': [97.0, 97.2, 91.2, 97.8, 96.9, test_acc * 100],
        'Color': ['#95a5a6', '#95a5a6', '#95a5a6', '#95a5a6', '#e74c3c', '#2ecc71']
    }
    
    bars = ax.bar(comparison_data['Model'], comparison_data['Accuracy'], 
                  color=comparison_data['Color'], edgecolor='white', linewidth=2, width=0.6)
    
    for bar, acc in zip(bars, comparison_data['Accuracy']):
        ax.text(bar.get_x() + bar.get_width()/2., bar.get_height() + 0.3,
                f'{acc:.2f}%', ha='center', va='bottom', fontweight='bold', fontsize=11)
    
    ax.set_ylabel('Test Accuracy (%)', fontsize=12)
    ax.set_title('Model Comparison: Our Approach vs. Literature', fontsize=14, fontweight='bold')
    ax.set_ylim(85, 102)
    ax.grid(axis='y', alpha=0.3)
    ax.axhline(y=test_acc * 100, color='#2ecc71', linestyle='--', alpha=0.5, lw=1.5)
    
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, 'model_comparison.png'), dpi=150, bbox_inches='tight')
    plt.close()
    print(f"[✓] Model comparison saved to results/model_comparison.png")
    
    # Step 8: Save comprehensive evaluation report
    print("\n" + "-"*40)
    print("  Saving Evaluation Report")
    print("-"*40)
    
    report_path = os.path.join(RESULTS_DIR, 'evaluation_report.txt')
    with open(report_path, 'w', encoding='utf-8') as f:
        f.write("="*70 + "\n")
        f.write("  BRAIN TUMOR MRI CLASSIFICATION - EVALUATION REPORT\n")
        f.write("  MobileNetV2 (Feature Extractor) + SVM (Classifier)\n")
        f.write("="*70 + "\n\n")
        
        f.write("MODEL ARCHITECTURE:\n")
        f.write(f"  Feature Extractor: MobileNetV2 (ImageNet pretrained, frozen)\n")
        f.write(f"  Feature Dimension: 1280 -> PCA -> {pca.n_components_}\n")
        f.write(f"  Classifier: SVM\n")
        f.write(f"  Best SVM Parameters: {svm_model.get_params()}\n\n")
        
        f.write("DATASET:\n")
        f.write(f"  Training images:   {len(y_train)}\n")
        f.write(f"  Validation images: {len(y_val)}\n")
        f.write(f"  Test images:       {len(y_test)}\n")
        f.write(f"  Classes:           {CLASS_NAMES}\n\n")
        
        f.write("OVERALL METRICS:\n")
        f.write(f"  Training Accuracy:    {train_acc*100:.2f}%\n")
        f.write(f"  Validation Accuracy:  {val_acc*100:.2f}%\n")
        f.write(f"  Test Accuracy:        {test_acc*100:.2f}%\n\n")
        
        f.write(f"  Macro Precision:  {precision_macro*100:.2f}%\n")
        f.write(f"  Macro Recall:     {recall_macro*100:.2f}%\n")
        f.write(f"  Macro F1-Score:   {f1_macro*100:.2f}%\n\n")
        
        f.write(f"  Micro Precision:  {precision_micro*100:.2f}%\n")
        f.write(f"  Micro Recall:     {recall_micro*100:.2f}%\n")
        f.write(f"  Micro F1-Score:   {f1_micro*100:.2f}%\n\n")
        
        f.write("DETAILED CLASSIFICATION REPORT:\n")
        f.write(classification_report(y_test, y_pred, target_names=CLASS_NAMES, digits=4))
        f.write("\n\n")
        
        f.write("CONFUSION MATRIX:\n")
        f.write(str(cm) + "\n\n")
        
        f.write("AUC SCORES:\n")
        for i in range(N_CLASSES):
            f.write(f"  {CLASS_NAMES[i]:<15}: {roc_auc[i]:.4f}\n")
        f.write(f"  {'Micro-avg':<15}: {roc_auc_micro:.4f}\n")
        f.write(f"  {'Macro-avg':<15}: {roc_auc_macro:.4f}\n\n")
        
        f.write("COMPARISON WITH BASE PAPER (MCACNN-SVM, Ke et al. 2026):\n")
        f.write(f"  Base Paper Accuracy:  96.90%\n")
        f.write(f"  Our Model Accuracy:   {test_acc*100:.2f}%\n")
        f.write(f"  Difference:           {(test_acc*100 - 96.90):+.2f}%\n\n")
        
        f.write("ADVANTAGES OF OUR APPROACH:\n")
        f.write(f"  1. Lightweight: MobileNetV2 (~3.4M params) vs Custom MCACNN\n")
        f.write(f"  2. No GPU training needed (features extracted using pretrained weights)\n")
        f.write(f"  3. Explainability: Grad-CAM heatmaps (see 05_gradcam_xai.py)\n")
        f.write(f"  4. Validation: 5-fold CV + separate validation set\n")
        f.write(f"  5. Practical: Fast inference, easy deployment\n")
    
    print(f"[✓] Evaluation report saved to results/evaluation_report.txt")
    
    # Final Summary
    print("\n" + "="*60)
    print("  EVALUATION COMPLETE ✓")
    print("="*60)
    print(f"  Test Accuracy:     {test_acc*100:.2f}%")
    print(f"  Macro F1-Score:    {f1_macro*100:.2f}%")
    print(f"  Macro AUC:         {roc_auc_macro:.4f}")
    print(f"\n  Generated files:")
    print(f"    -> results/confusion_matrix.png")
    print(f"    -> results/classification_report.png")
    print(f"    -> results/roc_curves.png")
    print(f"    -> results/model_comparison.png")
    print(f"    -> results/evaluation_report.txt")
    print(f"\n  -> Next step: Run 05_gradcam_xai.py")
    print("="*60)


if __name__ == "__main__":
    main()

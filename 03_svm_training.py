"""
=============================================================================
Step 3: FAST SVM Training (Optimized for Speed)
=============================================================================
Brain Tumor MRI Classification Project
- Uses PCA (1280 → 100) for aggressive dimensionality reduction
- Uses LinearSVC (much faster than SVC with RBF kernel)
- CalibratedClassifierCV for probability estimates
- Quick grid search with minimal parameter grid
- Total runtime target: < 5 minutes
=============================================================================
"""

import os
import sys
import numpy as np
import time
import joblib
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')
import seaborn as sns
from sklearn.svm import LinearSVC, SVC
from sklearn.calibration import CalibratedClassifierCV
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.model_selection import GridSearchCV, cross_val_score
from sklearn.metrics import accuracy_score, classification_report
import warnings
warnings.filterwarnings('ignore')

# ========================= CONFIGURATION =========================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
FEATURES_DIR = os.path.join(BASE_DIR, "features")
MODELS_DIR = os.path.join(BASE_DIR, "models")
RESULTS_DIR = os.path.join(BASE_DIR, "results")

CLASS_NAMES = ['glioma', 'meningioma', 'notumor', 'pituitary']

PCA_COMPONENTS = 200  # Balance between speed and accuracy
RANDOM_STATE = 42

# ========================= MAIN PIPELINE =========================

def main():
    total_start = time.time()
    
    print("\n" + "="*60)
    print("  BRAIN TUMOR MRI - FAST SVM TRAINING")
    print("  Optimized for speed with LinearSVC + PCA")
    print("="*60)
    
    os.makedirs(MODELS_DIR, exist_ok=True)
    os.makedirs(RESULTS_DIR, exist_ok=True)
    
    # Step 1: Load features
    print("\n[...] Loading features...")
    t = time.time()
    
    X_train = np.load(os.path.join(FEATURES_DIR, 'train_features.npy'))
    y_train = np.load(os.path.join(FEATURES_DIR, 'train_labels.npy'))
    X_val = np.load(os.path.join(FEATURES_DIR, 'val_features.npy'))
    y_val = np.load(os.path.join(FEATURES_DIR, 'val_labels.npy'))
    X_test = np.load(os.path.join(FEATURES_DIR, 'test_features.npy'))
    y_test = np.load(os.path.join(FEATURES_DIR, 'test_labels.npy'))
    
    print(f"[✓] Loaded in {time.time()-t:.1f}s — Train:{X_train.shape} Val:{X_val.shape} Test:{X_test.shape}")
    
    # Step 2: Scale + PCA
    print("\n[...] Scaling + PCA...")
    t = time.time()
    
    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_val_s = scaler.transform(X_val)
    X_test_s = scaler.transform(X_test)
    
    pca = PCA(n_components=PCA_COMPONENTS, random_state=RANDOM_STATE)
    X_train_p = pca.fit_transform(X_train_s)
    X_val_p = pca.transform(X_val_s)
    X_test_p = pca.transform(X_test_s)
    
    variance = np.sum(pca.explained_variance_ratio_) * 100
    print(f"[✓] Done in {time.time()-t:.1f}s — {X_train.shape[1]}D → {PCA_COMPONENTS}D ({variance:.1f}% variance)")
    
    # Plot PCA variance
    fig, ax = plt.subplots(figsize=(10, 5))
    cumvar = np.cumsum(pca.explained_variance_ratio_) * 100
    ax.plot(range(1, len(cumvar)+1), cumvar, 'b-', linewidth=2)
    ax.axhline(y=95, color='r', linestyle='--', alpha=0.7, label='95% variance')
    ax.axhline(y=variance, color='g', linestyle='--', alpha=0.7, label=f'{variance:.1f}% ({PCA_COMPONENTS} comp)')
    ax.set_xlabel('Components'); ax.set_ylabel('Cumulative Variance (%)')
    ax.set_title('PCA Explained Variance', fontweight='bold'); ax.legend(); ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, 'pca_variance.png'), dpi=150, bbox_inches='tight')
    plt.close()
    
    # Step 3: Quick multi-strategy search
    print("\n" + "-"*40)
    print("  Training Multiple SVM Variants")
    print("-"*40)
    
    results = {}
    
    # --- Strategy A: LinearSVC (fastest) ---
    print("\n  [A] LinearSVC...")
    t = time.time()
    
    best_linear_acc = 0
    best_linear_C = 1
    for C in [0.01, 0.1, 1, 10]:
        lsvc = LinearSVC(C=C, max_iter=5000, random_state=RANDOM_STATE, dual=True)
        lsvc.fit(X_train_p, y_train)
        val_acc = accuracy_score(y_val, lsvc.predict(X_val_p))
        print(f"      C={C:<6} → Val Acc: {val_acc*100:.2f}%")
        if val_acc > best_linear_acc:
            best_linear_acc = val_acc
            best_linear_C = C
    
    # Train best LinearSVC with calibration for probabilities
    lsvc_best = LinearSVC(C=best_linear_C, max_iter=5000, random_state=RANDOM_STATE, dual=True)
    calibrated_lsvc = CalibratedClassifierCV(lsvc_best, cv=3, method='sigmoid')
    calibrated_lsvc.fit(X_train_p, y_train)
    
    linear_train_acc = accuracy_score(y_train, calibrated_lsvc.predict(X_train_p))
    linear_val_acc = accuracy_score(y_val, calibrated_lsvc.predict(X_val_p))
    linear_test_acc = accuracy_score(y_test, calibrated_lsvc.predict(X_test_p))
    linear_time = time.time() - t
    
    results['LinearSVC'] = {
        'model': calibrated_lsvc, 'train': linear_train_acc,
        'val': linear_val_acc, 'test': linear_test_acc, 'time': linear_time,
        'params': f'C={best_linear_C}'
    }
    print(f"  [✓] LinearSVC done in {linear_time:.1f}s — "
          f"Train:{linear_train_acc*100:.2f}% Val:{linear_val_acc*100:.2f}% Test:{linear_test_acc*100:.2f}%")
    
    # --- Strategy B: RBF SVM with smart defaults ---
    print("\n  [B] RBF SVM (gamma=scale)...")
    t = time.time()
    
    best_rbf_acc = 0
    best_rbf_C = 10
    for C in [1, 10]:
        svc = SVC(C=C, kernel='rbf', gamma='scale', random_state=RANDOM_STATE)
        svc.fit(X_train_p, y_train)
        val_acc = accuracy_score(y_val, svc.predict(X_val_p))
        print(f"      C={C:<6} → Val Acc: {val_acc*100:.2f}%")
        if val_acc > best_rbf_acc:
            best_rbf_acc = val_acc
            best_rbf_C = C
    
    # Retrain best with probability
    rbf_best = SVC(C=best_rbf_C, kernel='rbf', gamma='scale', 
                   probability=True, random_state=RANDOM_STATE)
    rbf_best.fit(X_train_p, y_train)
    
    rbf_train_acc = accuracy_score(y_train, rbf_best.predict(X_train_p))
    rbf_val_acc = accuracy_score(y_val, rbf_best.predict(X_val_p))
    rbf_test_acc = accuracy_score(y_test, rbf_best.predict(X_test_p))
    rbf_time = time.time() - t
    
    results['RBF SVM'] = {
        'model': rbf_best, 'train': rbf_train_acc,
        'val': rbf_val_acc, 'test': rbf_test_acc, 'time': rbf_time,
        'params': f'C={best_rbf_C}, gamma=scale'
    }
    print(f"  [✓] RBF SVM done in {rbf_time:.1f}s — "
          f"Train:{rbf_train_acc*100:.2f}% Val:{rbf_val_acc*100:.2f}% Test:{rbf_test_acc*100:.2f}%")
    
    # Step 4: Pick the best model
    print("\n" + "-"*40)
    print("  MODEL SELECTION")
    print("-"*40)
    
    best_name = max(results, key=lambda k: results[k]['val'])
    best = results[best_name]
    best_model = best['model']
    
    print(f"\n  Results Summary:")
    print(f"  {'Model':<15} {'Train':>8} {'Val':>8} {'Test':>8} {'Time':>8}")
    print(f"  {'-'*47}")
    for name, r in results.items():
        marker = " ◄ BEST" if name == best_name else ""
        print(f"  {name:<15} {r['train']*100:>7.2f}% {r['val']*100:>7.2f}% "
              f"{r['test']*100:>7.2f}% {r['time']:>6.1f}s{marker}")
    
    print(f"\n  Selected: {best_name} ({best['params']})")
    
    # Step 5: Cross-validation on best
    print("\n  Running 5-fold CV on best model...")
    t = time.time()
    
    if best_name == 'LinearSVC':
        cv_model = LinearSVC(C=best_linear_C, max_iter=5000, random_state=RANDOM_STATE, dual=True)
    else:
        cv_model = SVC(C=best_rbf_C, kernel='rbf', gamma='scale', random_state=RANDOM_STATE)
    
    cv_scores = cross_val_score(cv_model, X_train_p, y_train, cv=5, scoring='accuracy', n_jobs=-1)
    print(f"  CV Scores: {[f'{s:.4f}' for s in cv_scores]}")
    print(f"  CV Mean: {cv_scores.mean()*100:.2f}% ± {cv_scores.std()*100:.2f}%  ({time.time()-t:.1f}s)")
    
    # Step 6: Detailed report
    test_pred = best_model.predict(X_test_p)
    print(f"\n  Classification Report (Test Set):")
    print("-"*60)
    print(classification_report(y_test, test_pred, target_names=CLASS_NAMES, digits=4))
    
    # Overfitting check
    gap = best['train'] - best['val']
    print(f"  Overfitting gap (train-val): {gap*100:.2f}%", end=" ")
    print("✓ OK" if gap < 0.05 else "⚠ Watch")
    
    # Step 7: Visualizations
    print("\n[...] Generating plots...")
    
    # GridSearch-style comparison
    fig, ax = plt.subplots(figsize=(10, 5))
    names = list(results.keys())
    train_accs = [results[n]['train']*100 for n in names]
    val_accs = [results[n]['val']*100 for n in names]
    test_accs = [results[n]['test']*100 for n in names]
    
    x = np.arange(len(names))
    w = 0.25
    ax.bar(x-w, train_accs, w, label='Train', color='#FF6B6B', edgecolor='white')
    ax.bar(x, val_accs, w, label='Val', color='#4ECDC4', edgecolor='white')
    ax.bar(x+w, test_accs, w, label='Test', color='#45B7D1', edgecolor='white')
    
    for i, (tr, vl, te) in enumerate(zip(train_accs, val_accs, test_accs)):
        ax.text(i-w, tr+0.3, f'{tr:.1f}%', ha='center', fontsize=9, fontweight='bold')
        ax.text(i, vl+0.3, f'{vl:.1f}%', ha='center', fontsize=9, fontweight='bold')
        ax.text(i+w, te+0.3, f'{te:.1f}%', ha='center', fontsize=9, fontweight='bold')
    
    ax.set_xticks(x); ax.set_xticklabels(names)
    ax.set_ylabel('Accuracy (%)'); ax.set_title('SVM Variant Comparison', fontweight='bold')
    ax.legend(); ax.grid(axis='y', alpha=0.3); ax.set_ylim(80, 105)
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, 'gridsearch_results.png'), dpi=150, bbox_inches='tight')
    plt.close()
    
    # Accuracy comparison
    fig, ax = plt.subplots(figsize=(8, 5))
    accs = [best['train'], best['val'], best['test'], cv_scores.mean()]
    labels = ['Training', 'Validation', 'Test', 'CV Mean']
    colors = ['#FF6B6B', '#4ECDC4', '#45B7D1', '#96CEB4']
    bars = ax.bar(labels, [a*100 for a in accs], color=colors, edgecolor='white', linewidth=2)
    for bar, acc in zip(bars, accs):
        ax.text(bar.get_x()+bar.get_width()/2., bar.get_height()+0.3,
                f'{acc*100:.2f}%', ha='center', fontweight='bold', fontsize=12)
    ax.set_ylabel('Accuracy (%)'); ax.set_ylim(0, 105)
    ax.set_title(f'MobileNetV2 + {best_name} — Best Model Accuracy', fontweight='bold')
    ax.grid(axis='y', alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, 'accuracy_comparison.png'), dpi=150, bbox_inches='tight')
    plt.close()
    
    print(f"[✓] Plots saved")
    
    # Step 8: Save everything
    print("\n[...] Saving models...")
    joblib.dump(best_model, os.path.join(MODELS_DIR, 'svm_model.joblib'))
    joblib.dump(scaler, os.path.join(MODELS_DIR, 'scaler.joblib'))
    joblib.dump(pca, os.path.join(MODELS_DIR, 'pca.joblib'))
    
    model_info = {
        'best_model_type': best_name,
        'best_params': best['params'],
        'train_accuracy': float(best['train']),
        'val_accuracy': float(best['val']),
        'test_accuracy': float(best['test']),
        'cv_scores': cv_scores.tolist(),
        'cv_mean': float(cv_scores.mean()),
        'feature_dim_original': int(X_train.shape[1]),
        'feature_dim_pca': PCA_COMPONENTS,
        'pca_variance_retained': float(variance),
    }
    np.save(os.path.join(MODELS_DIR, 'model_info.npy'), model_info)
    print(f"[✓] All saved to models/")
    
    total_time = time.time() - total_start
    
    # Summary
    print("\n" + "="*60)
    print("  SVM TRAINING COMPLETE ✓")
    print("="*60)
    print(f"  Best Model: {best_name} ({best['params']})")
    print(f"  PCA: {X_train.shape[1]} → {PCA_COMPONENTS} ({variance:.1f}% variance)")
    print(f"  Train: {best['train']*100:.2f}% | Val: {best['val']*100:.2f}% | Test: {best['test']*100:.2f}%")
    print(f"  CV: {cv_scores.mean()*100:.2f}% ± {cv_scores.std()*100:.2f}%")
    print(f"  Total time: {total_time:.1f}s ({total_time/60:.1f} min)")
    print(f"\n  → Next: Run 04_evaluation.py")
    print("="*60)


if __name__ == "__main__":
    main()

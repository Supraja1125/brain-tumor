"""
=============================================================================
Step 6: Prediction on New/External MRI Images
=============================================================================
Brain Tumor MRI Classification Project
- Loads saved SVM model, scaler, PCA, and MobileNetV2
- Preprocesses any input MRI image
- Extracts features → PCA → SVM prediction with confidence
- Generates Grad-CAM heatmap for the prediction
- Outputs a visual prediction report
=============================================================================

Usage:
    python 06_predict.py --image path/to/mri_image.jpg
    python 06_predict.py --image path/to/mri_image.jpg --no-gradcam
    python 06_predict.py --dir path/to/folder_of_images
"""

import os
import sys
import io
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
import argparse
import numpy as np
import cv2
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')
import joblib
import warnings
warnings.filterwarnings('ignore')

os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

import tensorflow as tf
from tensorflow.keras.applications import MobileNetV2 #type: ignore
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input #type: ignore
from tensorflow.keras.models import Model, load_model  #type: ignore
from tensorflow.keras.layers import GlobalAveragePooling2D #type: ignore

# ========================= CONFIGURATION =========================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR = os.path.join(BASE_DIR, "models")
RESULTS_DIR = os.path.join(BASE_DIR, "results")
PREDICTIONS_DIR = os.path.join(BASE_DIR, "predictions")

CLASS_NAMES = ['Glioma', 'Meningioma', 'No Tumor', 'Pituitary']
N_CLASSES = len(CLASS_NAMES)
IMG_SIZE = 224

# Color map for each class
CLASS_COLORS = {
    'Glioma': '#FF6B6B',
    'Meningioma': '#4ECDC4',
    'No Tumor': '#45B7D1',
    'Pituitary': '#96CEB4'
}

# ========================= MODEL LOADING =========================

def load_feature_extractor():
    """Load MobileNetV2 as feature extractor."""
    base_model = MobileNetV2(
        weights='imagenet',
        include_top=False,
        input_shape=(IMG_SIZE, IMG_SIZE, 3)
    )
    
    for layer in base_model.layers:
        layer.trainable = False
    
    x = base_model.output
    x = GlobalAveragePooling2D()(x)
    
    return Model(inputs=base_model.input, outputs=x)


def load_svm_pipeline():
    """Load trained SVM model, scaler, and PCA."""
    svm_path = os.path.join(MODELS_DIR, 'svm_model.joblib')
    scaler_path = os.path.join(MODELS_DIR, 'scaler.joblib')
    pca_path = os.path.join(MODELS_DIR, 'pca.joblib')
    
    for path, name in [(svm_path, 'SVM model'), (scaler_path, 'Scaler'), (pca_path, 'PCA')]:
        if not os.path.exists(path):
            print(f"[✗] {name} not found at {path}")
            print("    Please run 03_svm_training.py first!")
            sys.exit(1)
    
    svm_model = joblib.load(svm_path)
    scaler = joblib.load(scaler_path)
    pca = joblib.load(pca_path)
    
    return svm_model, scaler, pca


def load_gradcam_model():
    """Load the Grad-CAM compatible model."""
    gradcam_path = os.path.join(MODELS_DIR, 'gradcam_model.keras')
    
    # Fallback to .h5 if .keras not found
    if not os.path.exists(gradcam_path):
        gradcam_path = os.path.join(MODELS_DIR, 'gradcam_model.h5')
    
    if not os.path.exists(gradcam_path):
        print("[!] Grad-CAM model not found. Skipping heatmap generation.")
        print("    Run 05_gradcam_xai.py to generate it.")
        return None
    
    return load_model(gradcam_path)


# ========================= PREDICTION FUNCTIONS =========================

def preprocess_image(image_path):
    """Load and preprocess a single MRI image."""
    if not os.path.exists(image_path):
        print(f"[✗] Image not found: {image_path}")
        return None, None
    
    img = cv2.imread(image_path)
    if img is None:
        print(f"[✗] Could not read image: {image_path}")
        return None, None
    
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img_resized = cv2.resize(img, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_AREA)
    img_normalized = img_resized.astype(np.float32) / 255.0
    img_mobilenet = preprocess_input(img_normalized * 255.0)
    
    return img_normalized, np.expand_dims(img_mobilenet, axis=0)


def predict_single(image_path, feature_extractor, svm_model, scaler, pca, gradcam_model=None):
    """Make a prediction for a single MRI image."""
    img_original, img_preprocessed = preprocess_image(image_path)
    if img_original is None:
        return None
    
    # Extract features
    features = feature_extractor.predict(img_preprocessed, verbose=0)
    
    # Scale → PCA → SVM
    features_scaled = scaler.transform(features)
    features_pca = pca.transform(features_scaled)
    
    # SVM prediction
    pred_class = svm_model.predict(features_pca)[0]
    pred_proba = svm_model.predict_proba(features_pca)[0]
    
    result = {
        'image_path': image_path,
        'image': img_original,
        'predicted_class': CLASS_NAMES[pred_class],
        'predicted_index': pred_class,
        'confidence': pred_proba[pred_class],
        'all_probabilities': {CLASS_NAMES[i]: float(pred_proba[i]) for i in range(N_CLASSES)},
        'heatmap': None,
        'overlay': None
    }
    
    # Generate Grad-CAM if model is available
    if gradcam_model is not None:
        try:
            heatmap, overlay = generate_gradcam(gradcam_model, img_original, img_preprocessed)
            result['heatmap'] = heatmap
            result['overlay'] = overlay
        except Exception as e:
            print(f"    [!] Grad-CAM failed: {e}")
    
    return result


def generate_gradcam(model, img_original, img_preprocessed):
    """Generate Grad-CAM heatmap and overlay."""
    # Use 'out_relu' - MobileNetV2's known last conv layer
    last_conv_layer = 'out_relu'
    try:
        model.get_layer(last_conv_layer)
    except ValueError:
        # Fallback: find any conv layer
        for layer in reversed(model.layers):
            try:
                if len(layer.output.shape) == 4:
                    last_conv_layer = layer.name
                    break
            except (AttributeError, RuntimeError):
                continue
    
    grad_model = Model(
        inputs=model.input,
        outputs=[model.get_layer(last_conv_layer).output, model.output]
    )
    
    with tf.GradientTape() as tape:
        conv_outputs, predictions = grad_model(img_preprocessed)
        pred_class = tf.argmax(predictions[0])
        class_output = predictions[:, pred_class]
    
    grads = tape.gradient(class_output, conv_outputs)
    pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))
    
    conv_outputs = conv_outputs[0]
    heatmap = conv_outputs @ pooled_grads[..., tf.newaxis]
    heatmap = tf.squeeze(heatmap)
    heatmap = tf.maximum(heatmap, 0) / (tf.math.reduce_max(heatmap) + 1e-8)
    heatmap = heatmap.numpy()
    
    heatmap_resized = cv2.resize(heatmap, (IMG_SIZE, IMG_SIZE))
    heatmap_colored = cv2.applyColorMap(np.uint8(255 * heatmap_resized), cv2.COLORMAP_JET)
    heatmap_colored = cv2.cvtColor(heatmap_colored, cv2.COLOR_BGR2RGB) / 255.0
    
    overlay = heatmap_colored * 0.4 + img_original * 0.6
    overlay = np.clip(overlay, 0, 1)
    
    return heatmap_resized, overlay


def create_prediction_report(result, output_path=None):
    """Create a visual prediction report for a single image."""
    has_gradcam = result['heatmap'] is not None
    n_cols = 4 if has_gradcam else 2
    
    fig, axes = plt.subplots(1, n_cols, figsize=(5 * n_cols, 5))
    
    if not isinstance(axes, np.ndarray):
        axes = [axes]
    
    axes[0].imshow(result['image'])
    axes[0].set_title('Input MRI Image', fontsize=12, fontweight='bold')
    axes[0].axis('off')
    
    if has_gradcam:
        axes[1].imshow(result['heatmap'], cmap='jet')
        axes[1].set_title('Grad-CAM Heatmap', fontsize=12, fontweight='bold')
        axes[1].axis('off')
        
        axes[2].imshow(result['overlay'])
        axes[2].set_title('Heatmap Overlay', fontsize=12, fontweight='bold')
        axes[2].axis('off')
        
        prob_ax = axes[3]
    else:
        prob_ax = axes[1]
    
    probs = result['all_probabilities']
    classes = list(probs.keys())
    values = [probs[c] * 100 for c in classes]
    colors = [CLASS_COLORS.get(c, '#95a5a6') for c in classes]
    
    pred_idx = classes.index(result['predicted_class'])
    edge_colors = ['#333333' if i == pred_idx else 'white' for i in range(len(classes))]
    edge_widths = [3 if i == pred_idx else 1 for i in range(len(classes))]
    
    bars = prob_ax.barh(classes, values, color=colors, edgecolor=edge_colors, linewidth=edge_widths)
    
    for bar, val in zip(bars, values):
        prob_ax.text(bar.get_width() + 1, bar.get_y() + bar.get_height()/2.,
                     f'{val:.1f}%', ha='left', va='center', fontweight='bold', fontsize=11)
    
    prob_ax.set_xlabel('Confidence (%)', fontsize=11)
    prob_ax.set_title('Classification Probabilities', fontsize=12, fontweight='bold')
    prob_ax.set_xlim(0, 110)
    prob_ax.grid(axis='x', alpha=0.3)
    
    pred_color = CLASS_COLORS.get(result['predicted_class'], '#333333')
    fig.suptitle(
        f"Prediction: {result['predicted_class']}  |  Confidence: {result['confidence']*100:.1f}%",
        fontsize=16, fontweight='bold', color=pred_color, y=1.02
    )
    
    plt.tight_layout()
    
    if output_path:
        plt.savefig(output_path, dpi=150, bbox_inches='tight')
        plt.close()
    else:
        img_name = os.path.splitext(os.path.basename(result['image_path']))[0]
        save_path = os.path.join(PREDICTIONS_DIR, f'prediction_{img_name}.png')
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close()
        output_path = save_path
    
    return output_path


# ========================= MAIN =========================

def main():
    parser = argparse.ArgumentParser(
        description='Brain Tumor MRI Prediction — MobileNetV2 + SVM',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python 06_predict.py --image test_scan.jpg
  python 06_predict.py --image brain_mri.png --no-gradcam
  python 06_predict.py --dir folder_of_scans/
        """
    )
    parser.add_argument('--image', type=str, help='Path to a single MRI image')
    parser.add_argument('--dir', type=str, help='Path to a directory of MRI images')
    parser.add_argument('--no-gradcam', action='store_true', help='Skip Grad-CAM heatmap generation')
    
    args = parser.parse_args()
    
    if not args.image and not args.dir:
        print("\n[!] No input specified. Please provide --image or --dir argument.")
        print("    Example: python 06_predict.py --image path/to/mri.jpg")
        parser.print_help()
        sys.exit(1)
    
    print("\n" + "="*60)
    print("  BRAIN TUMOR MRI - PREDICTION")
    print("  MobileNetV2 + SVM Hybrid Model")
    print("="*60)
    
    os.makedirs(PREDICTIONS_DIR, exist_ok=True)
    
    # Load models
    print("\n[...] Loading models...")
    feature_extractor = load_feature_extractor()
    svm_model, scaler, pca = load_svm_pipeline()
    
    gradcam_model = None
    if not args.no_gradcam:
        gradcam_model = load_gradcam_model()
    
    print(f"[✓] All models loaded successfully")
    print(f"    Pipeline: Image → MobileNetV2(1280D) → Scale → PCA({pca.n_components_}D) → SVM")
    
    # Collect images to process
    image_paths = []
    
    if args.image:
        image_paths.append(args.image)
    
    if args.dir:
        if not os.path.exists(args.dir):
            print(f"[✗] Directory not found: {args.dir}")
            sys.exit(1)
        
        valid_exts = {'.jpg', '.jpeg', '.png', '.bmp', '.tif', '.tiff'}
        for f in sorted(os.listdir(args.dir)):
            if os.path.splitext(f)[1].lower() in valid_exts:
                image_paths.append(os.path.join(args.dir, f))
        
        print(f"[✓] Found {len(image_paths)} images in {args.dir}")
    
    if not image_paths:
        print("[✗] No valid images found!")
        sys.exit(1)
    
    # Process each image
    print("\n" + "-"*40)
    print("  Processing Predictions")
    print("-"*40)
    
    results = []
    
    for i, img_path in enumerate(image_paths):
        print(f"\n  [{i+1}/{len(image_paths)}] {os.path.basename(img_path)}")
        
        result = predict_single(img_path, feature_extractor, svm_model, scaler, pca, gradcam_model)
        
        if result is None:
            continue
        
        results.append(result)
        
        print(f"    Prediction: {result['predicted_class']}")
        print(f"    Confidence: {result['confidence']*100:.1f}%")
        print(f"    All probabilities:")
        for cls, prob in sorted(result['all_probabilities'].items(), key=lambda x: -x[1]):
            marker = " <--" if cls == result['predicted_class'] else ""
            print(f"      {cls:15s}: {prob*100:6.2f}%{marker}")
        
        report_path = create_prediction_report(result)
        print(f"    Report saved: {report_path}")
    
    # Summary
    print("\n" + "="*60)
    print("  PREDICTION COMPLETE ✓")
    print("="*60)
    print(f"  Total images processed: {len(results)}")
    
    if results:
        pred_counts = {}
        for r in results:
            cls = r['predicted_class']
            pred_counts[cls] = pred_counts.get(cls, 0) + 1
        
        print(f"\n  Prediction Summary:")
        for cls, count in sorted(pred_counts.items()):
            print(f"    {cls:15s}: {count} image(s)")
        
        avg_conf = np.mean([r['confidence'] for r in results])
        print(f"\n  Average confidence: {avg_conf*100:.1f}%")
        print(f"  Reports saved to: {PREDICTIONS_DIR}/")
    
    print("="*60)


if __name__ == "__main__":
    main()

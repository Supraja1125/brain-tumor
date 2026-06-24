"""
=============================================================================
Brain Tumor MRI Classification — Flask Web Application
=============================================================================
Loads ONLY the saved models (no retraining) and serves a web interface:
  - Upload MRI images
  - Get instant classification (Glioma / Meningioma / No Tumor / Pituitary)
  - View Grad-CAM heatmap overlays
  - See confidence scores for all classes

Usage:
    python app.py
    Then open http://localhost:5000 in your browser.
=============================================================================
"""

import os
import sys
import io
import base64
import numpy as np
import cv2
import warnings
warnings.filterwarnings('ignore')

os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

from flask import Flask, request, jsonify, send_from_directory
from flask_cors import CORS
import joblib

import tensorflow as tf
from tensorflow.keras.applications import MobileNetV2  # type: ignore
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input  # type: ignore
from tensorflow.keras.models import Model, load_model  # type: ignore
from tensorflow.keras.layers import GlobalAveragePooling2D  # type: ignore

# ========================= CONFIGURATION =========================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR = os.path.join(BASE_DIR, "models")
FRONTEND_DIR = os.path.join(BASE_DIR, "frontend")

CLASS_NAMES = ['Glioma', 'Meningioma', 'No Tumor', 'Pituitary']
N_CLASSES = len(CLASS_NAMES)
IMG_SIZE = 224

# ========================= LOAD MODELS (ONCE) =========================

print("\n" + "=" * 60)
print("  Loading saved models (one-time)...")
print("=" * 60)

# 1. SVM pipeline
svm_model = joblib.load(os.path.join(MODELS_DIR, 'svm_model.joblib'))
scaler = joblib.load(os.path.join(MODELS_DIR, 'scaler.joblib'))
pca = joblib.load(os.path.join(MODELS_DIR, 'pca.joblib'))
print("[OK] SVM model + Scaler + PCA loaded")

# 2. MobileNetV2 feature extractor
base_model = MobileNetV2(weights='imagenet', include_top=False, input_shape=(IMG_SIZE, IMG_SIZE, 3))
for layer in base_model.layers:
    layer.trainable = False
x = GlobalAveragePooling2D()(base_model.output)
feature_extractor = Model(inputs=base_model.input, outputs=x)
print("[OK] MobileNetV2 feature extractor loaded")

# # 3. Grad-CAM model
# # gradcam_model = None
# # gradcam_path = os.path.join(MODELS_DIR, 'gradcam_model.keras')
# gradcam_model = None
# print("[INFO] Grad-CAM temporarily disabled")
# if not os.path.exists(gradcam_path):
#     gradcam_path = os.path.join(MODELS_DIR, 'gradcam_model.h5')

# if os.path.exists(gradcam_path):
#     gradcam_model = load_model(gradcam_path)
#     print("[OK] Grad-CAM model loaded")
# else:
#     print("[!!] Grad-CAM model not found — heatmaps will be disabled")

# print("=" * 60)
# print("  All models ready! Starting server...")
# print("=" * 60 + "\n")

# 3. Grad-CAM model (DISABLED)
gradcam_model = None
print("[INFO] Grad-CAM temporarily disabled")

print("=" * 60)
print("  All models ready! Starting server...")
print("=" * 60 + "\n")

# ========================= FLASK APP =========================

app = Flask(__name__, static_folder=FRONTEND_DIR)
CORS(app)


def preprocess_uploaded_image(file_bytes):
    """Convert uploaded file bytes to preprocessed image arrays."""
    nparr = np.frombuffer(file_bytes, np.uint8)
    img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    if img is None:
        return None, None, None

    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img_resized = cv2.resize(img_rgb, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_AREA)
    img_normalized = img_resized.astype(np.float32) / 255.0
    img_mobilenet = preprocess_input(img_resized.astype(np.float32))
    img_batch = np.expand_dims(img_mobilenet, axis=0)

    return img_normalized, img_batch, img_resized


def generate_gradcam(model, img_normalized, img_batch):
    """Generate Grad-CAM heatmap and overlay."""
    last_conv_layer = 'out_relu'
    try:
        model.get_layer(last_conv_layer)
    except ValueError:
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
        conv_outputs, predictions = grad_model(img_batch)
        pred_class = tf.argmax(predictions[0])
        class_output = predictions[:, pred_class]

    grads = tape.gradient(class_output, conv_outputs)
    pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))

    conv_outputs = conv_outputs[0]
    heatmap = conv_outputs @ pooled_grads[..., tf.newaxis]
    heatmap = tf.squeeze(heatmap)
    heatmap = tf.maximum(heatmap, 0) / (tf.math.reduce_max(heatmap) + 1e-8)
    heatmap = heatmap.numpy()

    # Resize and colorize heatmap
    heatmap_resized = cv2.resize(heatmap, (IMG_SIZE, IMG_SIZE))
    heatmap_colored = cv2.applyColorMap(np.uint8(255 * heatmap_resized), cv2.COLORMAP_JET)
    heatmap_colored = cv2.cvtColor(heatmap_colored, cv2.COLOR_BGR2RGB) / 255.0

    # Create overlay
    overlay = heatmap_colored * 0.4 + img_normalized * 0.6
    overlay = np.clip(overlay, 0, 1)

    return heatmap_resized, overlay


def numpy_to_base64(img_array, is_heatmap=False):
    """Convert numpy image array to base64 PNG string."""
    if is_heatmap:
        img_colored = cv2.applyColorMap(np.uint8(255 * img_array), cv2.COLORMAP_JET)
        img_uint8 = img_colored
    else:
        img_uint8 = np.uint8(img_array * 255)
        img_uint8 = cv2.cvtColor(img_uint8, cv2.COLOR_RGB2BGR)

    _, buffer = cv2.imencode('.png', img_uint8)
    return base64.b64encode(buffer).decode('utf-8')


# ========================= ROUTES =========================

@app.route('/')
def index():
    return send_from_directory(FRONTEND_DIR, 'index.html')


@app.route('/<path:path>')
def serve_static(path):
    return send_from_directory(FRONTEND_DIR, path)


@app.route('/api/predict', methods=['POST'])
def predict():
    """Handle MRI image upload and return prediction + Grad-CAM."""
    if 'image' not in request.files:
        return jsonify({'error': 'No image uploaded'}), 400

    file = request.files['image']
    if file.filename == '':
        return jsonify({'error': 'No file selected'}), 400

    try:
        file_bytes = file.read()
        img_normalized, img_batch, img_resized = preprocess_uploaded_image(file_bytes)

        if img_normalized is None:
            return jsonify({'error': 'Could not read the image file'}), 400

        # SVM Prediction: features -> scale -> PCA -> SVM
        features = feature_extractor.predict(img_batch, verbose=0)
        features_scaled = scaler.transform(features)
        features_pca = pca.transform(features_scaled)

        pred_class = int(svm_model.predict(features_pca)[0])
        pred_proba = svm_model.predict_proba(features_pca)[0]

        # Build probabilities dict
        probabilities = {}
        for i, name in enumerate(CLASS_NAMES):
            probabilities[name] = round(float(pred_proba[i]) * 100, 2)

        # Original image as base64
        original_b64 = numpy_to_base64(img_normalized)

        # Grad-CAM
        heatmap_b64 = None
        overlay_b64 = None
        if gradcam_model is not None:
            try:
                heatmap, overlay = generate_gradcam(gradcam_model, img_normalized, img_batch)
                heatmap_b64 = numpy_to_base64(heatmap, is_heatmap=True)
                overlay_b64 = numpy_to_base64(overlay)
            except Exception as e:
                print(f"[!] Grad-CAM error: {e}")

        result = {
            'prediction': CLASS_NAMES[pred_class],
            'confidence': round(float(pred_proba[pred_class]) * 100, 2),
            'probabilities': probabilities,
            'original_image': original_b64,
            'heatmap_image': heatmap_b64,
            'overlay_image': overlay_b64,
        }

        return jsonify(result)

    except Exception as e:
        print(f"[ERROR] Prediction failed: {e}")
        import traceback
        traceback.print_exc()
        return jsonify({'error': f'Prediction failed: {str(e)}'}), 500


@app.route('/api/health', methods=['GET'])
def health():
    return jsonify({
        'status': 'ok',
        'models_loaded': True,
        'gradcam_available': gradcam_model is not None,
        'classes': CLASS_NAMES,
        'pipeline': f'MobileNetV2(1280D) -> Scale -> PCA({pca.n_components_}D) -> SVM'
    })


if __name__ == '__main__':
    print("\n  Open your browser at: http://localhost:5000\n")
    app.run(host='0.0.0.0', port=5000, debug=False)

"""
=============================================================================
Step 5: Explainability with Grad-CAM (XAI)
=============================================================================
Brain Tumor MRI Classification Project
- Builds a MobileNetV2 + classification head for Grad-CAM compatibility
- Fine-tunes only the classification head (few epochs)
- Generates Grad-CAM heatmaps showing tumor-relevant regions
- Creates visualization grids for each tumor class
=============================================================================
"""

import os
import sys
import io
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
import numpy as np
import cv2
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')
import warnings
warnings.filterwarnings('ignore')

os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

import tensorflow as tf
from tensorflow.keras.applications import MobileNetV2 #type: ignore
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input #type: ignore
from tensorflow.keras.models import Model #type: ignore
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D, Dropout #type: ignore
from tensorflow.keras.optimizers import Adam #type: ignore
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau  #type: ignore
from tensorflow.keras.utils import to_categorical #type: ignore

# ========================= CONFIGURATION =========================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PREPROCESSED_DIR = os.path.join(BASE_DIR, "preprocessed_data")
MODELS_DIR = os.path.join(BASE_DIR, "models")
RESULTS_DIR = os.path.join(BASE_DIR, "results")

CLASS_NAMES = ['Glioma', 'Meningioma', 'No Tumor', 'Pituitary']
N_CLASSES = len(CLASS_NAMES)
IMG_SIZE = 224

# Grad-CAM model training config
GRADCAM_EPOCHS = 10
GRADCAM_BATCH_SIZE = 32
GRADCAM_LR = 1e-4

# Number of sample images per class for Grad-CAM visualization
N_SAMPLES_PER_CLASS = 3

# ========================= GRAD-CAM FUNCTIONS =========================

def build_gradcam_model():
    """Build MobileNetV2 with a small classification head for Grad-CAM.
    
    Architecture:
        MobileNetV2 (frozen) → GAP → Dense(256) → Dropout → Dense(4, softmax)
    
    Only the classification head is trainable — the MobileNet backbone is frozen.
    """
    print("\n[...] Building Grad-CAM compatible model...")
    
    base_model = MobileNetV2(
        weights='imagenet',
        include_top=False,
        input_shape=(IMG_SIZE, IMG_SIZE, 3)
    )
    
    # Freeze base model
    for layer in base_model.layers:
        layer.trainable = False
    
    # Add classification head
    x = base_model.output
    x = GlobalAveragePooling2D(name='gap')(x)
    x = Dense(256, activation='relu', name='dense_head')(x)
    x = Dropout(0.3, name='dropout_head')(x)
    outputs = Dense(N_CLASSES, activation='softmax', name='predictions')(x)
    
    model = Model(inputs=base_model.input, outputs=outputs)
    
    model.compile(
        optimizer=Adam(learning_rate=GRADCAM_LR),
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )
    
    trainable = sum(1 for layer in model.layers if layer.trainable)
    total = len(model.layers)
    print(f"[✓] Model built: {total} layers, {trainable} trainable")
    
    return model


def train_gradcam_model(model, X_train, y_train, X_val, y_val):
    """Fine-tune only the classification head for Grad-CAM.
    
    This lightweight training step allows Grad-CAM to compute meaningful
    gradients through the classification head back to the conv layers.
    """
    print("\n[...] Training classification head for Grad-CAM...")
    
    # Preprocess images for MobileNetV2
    X_train_pp = preprocess_input(X_train * 255.0)
    X_val_pp = preprocess_input(X_val * 255.0)
    
    # One-hot encode labels
    y_train_cat = to_categorical(y_train, N_CLASSES)
    y_val_cat = to_categorical(y_val, N_CLASSES)
    
    callbacks = [
        EarlyStopping(monitor='val_accuracy', patience=3, restore_best_weights=True, verbose=1),
        ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=2, verbose=1)
    ]
    
    history = model.fit(
        X_train_pp, y_train_cat,
        validation_data=(X_val_pp, y_val_cat),
        epochs=GRADCAM_EPOCHS,
        batch_size=GRADCAM_BATCH_SIZE,
        callbacks=callbacks,
        verbose=1
    )
    
    # Evaluate
    val_loss, val_acc = model.evaluate(X_val_pp, y_val_cat, verbose=0)
    print(f"[✓] Grad-CAM model trained — Val Accuracy: {val_acc*100:.2f}%")
    
    return model, history


def get_gradcam_heatmap(model, img_array, last_conv_layer_name='out_relu'):
    """Generate Grad-CAM heatmap for a single image.
    
    Grad-CAM computes the gradient of the top predicted class with respect
    to the activations of the last convolutional layer, then weights each
    activation map by the average gradient to produce a heatmap.
    
    Args:
        model: The trained classification model
        img_array: Single image array, shape (1, 224, 224, 3)
        last_conv_layer_name: Name of the last convolutional layer in MobileNetV2
    
    Returns:
        heatmap: Grad-CAM heatmap, shape (H, W), values in [0, 1]
        pred_class: Predicted class index
        confidence: Prediction confidence
    """
    # Create a model that outputs both the conv layer activations and predictions
    grad_model = Model(
        inputs=model.input,
        outputs=[
            model.get_layer(last_conv_layer_name).output,
            model.output
        ]
    )
    
    # Compute gradient of top class w.r.t. conv layer activations
    with tf.GradientTape() as tape:
        conv_outputs, predictions = grad_model(img_array)
        pred_class = tf.argmax(predictions[0])
        class_output = predictions[:, pred_class]
    
    # Gradients of the predicted class w.r.t. the conv layer output
    grads = tape.gradient(class_output, conv_outputs)
    
    # Global average pooling of gradients (importance weights)
    pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))
    
    # Weight the conv output channels by gradient importance
    conv_outputs = conv_outputs[0]
    heatmap = conv_outputs @ pooled_grads[..., tf.newaxis]
    heatmap = tf.squeeze(heatmap)
    
    # ReLU and normalize
    heatmap = tf.maximum(heatmap, 0) / (tf.math.reduce_max(heatmap) + 1e-8)
    heatmap = heatmap.numpy()
    
    confidence = float(predictions[0][pred_class].numpy())
    
    return heatmap, int(pred_class.numpy()), confidence


def overlay_heatmap(img, heatmap, alpha=0.4, colormap=cv2.COLORMAP_JET):
    """Overlay Grad-CAM heatmap on the original image.
    
    Args:
        img: Original image (H, W, 3), values in [0, 1]
        heatmap: Grad-CAM heatmap (h, w), values in [0, 1]
        alpha: Transparency of the heatmap overlay
        colormap: OpenCV colormap to use
    
    Returns:
        superimposed: Image with heatmap overlay (H, W, 3), values in [0, 1]
    """
    # Resize heatmap to match image size
    heatmap_resized = cv2.resize(heatmap, (img.shape[1], img.shape[0]))
    
    # Apply colormap
    heatmap_colored = cv2.applyColorMap(np.uint8(255 * heatmap_resized), colormap)
    heatmap_colored = cv2.cvtColor(heatmap_colored, cv2.COLOR_BGR2RGB) / 255.0
    
    # Superimpose
    superimposed = heatmap_colored * alpha + img * (1 - alpha)
    superimposed = np.clip(superimposed, 0, 1)
    
    return superimposed


def find_last_conv_layer(model):
    """Find the name of the last convolutional layer in the model."""
    # MobileNetV2's last conv layer is always 'out_relu'
    try:
        model.get_layer('out_relu')
        return 'out_relu'
    except ValueError:
        pass
    # Fallback: search for conv layers
    for layer in reversed(model.layers):
        try:
            shape = layer.output.shape
            if len(shape) == 4:
                return layer.name
        except (AttributeError, RuntimeError):
            continue
    return None


# ========================= MAIN PIPELINE =========================

def main():
    print("\n" + "="*60)
    print("  BRAIN TUMOR MRI - GRAD-CAM EXPLAINABILITY (XAI)")
    print("  Visualizing Model Decision Regions")
    print("="*60)
    
    os.makedirs(RESULTS_DIR, exist_ok=True)
    os.makedirs(MODELS_DIR, exist_ok=True)
    
    # Step 1: Load data
    print("\n[...] Loading preprocessed data...")
    
    try:
        X_train = np.load(os.path.join(PREPROCESSED_DIR, 'X_train.npy'))
        y_train = np.load(os.path.join(PREPROCESSED_DIR, 'y_train.npy'))
        X_val = np.load(os.path.join(PREPROCESSED_DIR, 'X_val.npy'))
        y_val = np.load(os.path.join(PREPROCESSED_DIR, 'y_val.npy'))
        X_test = np.load(os.path.join(PREPROCESSED_DIR, 'X_test.npy'))
        y_test = np.load(os.path.join(PREPROCESSED_DIR, 'y_test.npy'))
    except FileNotFoundError:
        print("[✗] Preprocessed data not found. Run 01_data_preprocessing.py first!")
        sys.exit(1)
    
    print(f"[✓] Data loaded — Train: {len(X_train)}, Val: {len(X_val)}, Test: {len(X_test)}")
    
    # Step 2: Build and train Grad-CAM model
    gradcam_model_path = os.path.join(MODELS_DIR, 'gradcam_model.keras')
    
    model = build_gradcam_model()
    model, history = train_gradcam_model(model, X_train, y_train, X_val, y_val)
    
    # Save the model
    model.save(gradcam_model_path)
    print(f"[✓] Grad-CAM model saved to {gradcam_model_path}")
    
    # Use 'out_relu' - MobileNetV2's last conv layer
    last_conv_layer = 'out_relu'
    print(f"[OK] Last convolutional layer: {last_conv_layer}")
    
    # Step 3: Generate Grad-CAM heatmaps for each class
    print("\n" + "-"*40)
    print("  Generating Grad-CAM Heatmaps")
    print("-"*40)
    
    # Create a comprehensive grid: rows = classes, cols = [Original, Heatmap, Overlay] × N_SAMPLES
    fig, axes = plt.subplots(
        N_CLASSES, N_SAMPLES_PER_CLASS * 3,
        figsize=(5 * N_SAMPLES_PER_CLASS * 3, 5 * N_CLASSES)
    )
    
    for class_idx in range(N_CLASSES):
        class_name = CLASS_NAMES[class_idx]
        print(f"\n  Processing class: {class_name}")
        
        # Get test images for this class
        class_mask = y_test == class_idx
        class_images = X_test[class_mask]
        
        if len(class_images) == 0:
            print(f"    [!] No test images found for {class_name}")
            continue
        
        # Select random samples
        n_available = min(N_SAMPLES_PER_CLASS, len(class_images))
        sample_indices = np.random.choice(len(class_images), n_available, replace=False)
        
        for sample_idx, img_idx in enumerate(sample_indices):
            img = class_images[img_idx]
            
            # Preprocess for model
            img_preprocessed = preprocess_input(np.expand_dims(img * 255.0, axis=0))
            
            # Generate Grad-CAM
            try:
                heatmap, pred_class, confidence = get_gradcam_heatmap(
                    model, img_preprocessed, last_conv_layer
                )
                
                # Create overlay
                overlay = overlay_heatmap(img, heatmap, alpha=0.4)
                
                # Resize heatmap for display
                heatmap_display = cv2.resize(heatmap, (IMG_SIZE, IMG_SIZE))
                
                # Plot: Original | Heatmap | Overlay
                col_base = sample_idx * 3
                
                # Original
                axes[class_idx, col_base].imshow(img)
                axes[class_idx, col_base].set_title(
                    f'Original\n{class_name}', fontsize=10, fontweight='bold'
                )
                axes[class_idx, col_base].axis('off')
                
                # Heatmap
                axes[class_idx, col_base + 1].imshow(heatmap_display, cmap='jet')
                axes[class_idx, col_base + 1].set_title(
                    f'Grad-CAM Heatmap\nPred: {CLASS_NAMES[pred_class]}', fontsize=10
                )
                axes[class_idx, col_base + 1].axis('off')
                
                # Overlay
                axes[class_idx, col_base + 2].imshow(overlay)
                axes[class_idx, col_base + 2].set_title(
                    f'Overlay\nConf: {confidence*100:.1f}%', fontsize=10
                )
                axes[class_idx, col_base + 2].axis('off')
                
                print(f"    Sample {sample_idx+1}: Pred={CLASS_NAMES[pred_class]}, Conf={confidence*100:.1f}%")
                
            except Exception as e:
                print(f"    [!] Error generating Grad-CAM for sample {sample_idx+1}: {e}")
                for k in range(3):
                    axes[class_idx, sample_idx * 3 + k].axis('off')
    
    plt.suptitle(
        'Grad-CAM Explainability - MobileNetV2 Brain Tumor Classification\n'
        'Highlighting regions the model focuses on for each prediction',
        fontsize=16, fontweight='bold', y=1.01
    )
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, 'gradcam_grid.png'), dpi=150, bbox_inches='tight')
    plt.close()
    print(f"\n[✓] Grad-CAM grid saved to results/gradcam_grid.png")
    
    # Step 4: Generate individual class Grad-CAM visualizations
    print("\n" + "-"*40)
    print("  Generating Individual Class Visualizations")
    print("-"*40)
    
    for class_idx in range(N_CLASSES):
        class_name = CLASS_NAMES[class_idx]
        class_mask = y_test == class_idx
        class_images = X_test[class_mask]
        
        if len(class_images) == 0:
            continue
        
        fig, axes_cls = plt.subplots(2, 4, figsize=(20, 10))
        
        n_show = min(4, len(class_images))
        sample_indices = np.random.choice(len(class_images), n_show, replace=False)
        
        for j, img_idx in enumerate(sample_indices):
            img = class_images[img_idx]
            img_preprocessed = preprocess_input(np.expand_dims(img * 255.0, axis=0))
            
            try:
                heatmap, pred_class, confidence = get_gradcam_heatmap(
                    model, img_preprocessed, last_conv_layer
                )
                overlay = overlay_heatmap(img, heatmap)
                
                # Original
                axes_cls[0, j].imshow(img)
                axes_cls[0, j].set_title(f'Original MRI', fontsize=11)
                axes_cls[0, j].axis('off')
                
                # Overlay
                axes_cls[1, j].imshow(overlay)
                pred_label = CLASS_NAMES[pred_class]
                color = 'green' if pred_class == class_idx else 'red'
                axes_cls[1, j].set_title(
                    f'Pred: {pred_label} ({confidence*100:.1f}%)',
                    fontsize=11, color=color, fontweight='bold'
                )
                axes_cls[1, j].axis('off')
                
            except Exception as e:
                axes_cls[0, j].axis('off')
                axes_cls[1, j].axis('off')
        
        # Hide unused axes
        for j in range(n_show, 4):
            axes_cls[0, j].axis('off')
            axes_cls[1, j].axis('off')
        
        fig.suptitle(
            f'Grad-CAM Analysis - {class_name}\n'
            f'Top row: Original MRI | Bottom row: Grad-CAM overlay with prediction',
            fontsize=14, fontweight='bold'
        )
        plt.tight_layout()
        plt.savefig(
            os.path.join(RESULTS_DIR, f'gradcam_{class_name.lower().replace(" ", "_")}.png'),
            dpi=150, bbox_inches='tight'
        )
        plt.close()
        print(f"[✓] Saved gradcam_{class_name.lower().replace(' ', '_')}.png")
    
    # Step 5: Plot training history
    print("\n" + "-"*40)
    print("  Saving Training History")
    print("-"*40)
    
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    # Accuracy
    axes[0].plot(history.history['accuracy'], label='Train', linewidth=2, color='#FF6B6B')
    axes[0].plot(history.history['val_accuracy'], label='Validation', linewidth=2, color='#4ECDC4')
    axes[0].set_title('Grad-CAM Model - Accuracy', fontsize=13, fontweight='bold')
    axes[0].set_xlabel('Epoch')
    axes[0].set_ylabel('Accuracy')
    axes[0].legend()
    axes[0].grid(alpha=0.3)
    
    # Loss
    axes[1].plot(history.history['loss'], label='Train', linewidth=2, color='#FF6B6B')
    axes[1].plot(history.history['val_loss'], label='Validation', linewidth=2, color='#4ECDC4')
    axes[1].set_title('Grad-CAM Model - Loss', fontsize=13, fontweight='bold')
    axes[1].set_xlabel('Epoch')
    axes[1].set_ylabel('Loss')
    axes[1].legend()
    axes[1].grid(alpha=0.3)
    
    plt.suptitle('Classification Head Training (for Grad-CAM)', fontsize=14, fontweight='bold', y=1.02)
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, 'gradcam_training_history.png'), dpi=150, bbox_inches='tight')
    plt.close()
    print(f"[✓] Training history saved to results/gradcam_training_history.png")
    
    # Summary
    print("\n" + "="*60)
    print("  GRAD-CAM XAI COMPLETE ✓")
    print("="*60)
    print(f"  Generated visualizations:")
    print(f"    -> results/gradcam_grid.png (all classes)")
    for cls in CLASS_NAMES:
        fname = f"gradcam_{cls.lower().replace(' ', '_')}.png"
        print(f"    -> results/{fname}")
    print(f"    -> results/gradcam_training_history.png")
    print(f"\n  Key insight: Heatmaps show which brain regions")
    print(f"  the model focuses on for each tumor type prediction.")
    print(f"  This provides interpretability for clinical use.")
    print(f"\n  -> Next step: Run 06_predict.py --image <path>")
    print("="*60)


if __name__ == "__main__":
    main()

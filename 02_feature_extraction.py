"""
=============================================================================
Step 2: Feature Extraction using MobileNetV2
=============================================================================
Brain Tumor MRI Classification Project
- Uses pretrained MobileNetV2 (ImageNet weights) as a fixed feature extractor
- Extracts 1280-dimensional feature vectors from each image
- All MobileNet layers are FROZEN (no fine-tuning)
- Saves feature vectors for SVM training
=============================================================================
"""

import os
import sys
import numpy as np
import time
import warnings
warnings.filterwarnings('ignore')

# Suppress TensorFlow warnings
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

import tensorflow as tf
from tensorflow.keras.applications import MobileNetV2  #type: ignore
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input #type: ignore
from tensorflow.keras.models import Model #type: ignore
from tensorflow.keras.layers import GlobalAveragePooling2D #type: ignore
from tqdm import tqdm

# ========================= CONFIGURATION =========================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PREPROCESSED_DIR = os.path.join(BASE_DIR, "preprocessed_data")
FEATURES_DIR = os.path.join(BASE_DIR, "features")
RESULTS_DIR = os.path.join(BASE_DIR, "results")

BATCH_SIZE = 32  # Batch size for feature extraction
IMG_SIZE = 224

# ========================= HELPER FUNCTIONS =========================

def create_feature_extractor():
    """Build MobileNetV2 feature extractor.
    
    Architecture:
        MobileNetV2 (ImageNet pretrained, include_top=False)
        → GlobalAveragePooling2D
        → 1280-dimensional feature vector
    
    All layers are frozen — pure feature extraction, no training.
    """
    print("\n[...] Building MobileNetV2 feature extractor...")
    
    # Load MobileNetV2 without the classification head
    base_model = MobileNetV2(
        weights='imagenet',
        include_top=False,
        input_shape=(IMG_SIZE, IMG_SIZE, 3)
    )
    
    # Freeze all layers
    for layer in base_model.layers:
        layer.trainable = False
    
    # Add global average pooling
    x = base_model.output
    x = GlobalAveragePooling2D()(x)
    
    # Build model
    feature_extractor = Model(inputs=base_model.input, outputs=x)
    
    # Print summary
    total_params = feature_extractor.count_params()
    print(f"[✓] MobileNetV2 loaded successfully!")
    print(f"    Total parameters: {total_params:,} (all frozen)")
    print(f"    Output feature dimension: 1280")
    print(f"    Input shape: ({IMG_SIZE}, {IMG_SIZE}, 3)")
    
    return feature_extractor


def extract_features(model, X_data, desc="Extracting"):
    """Extract features from images using the MobileNetV2 model.
    
    Args:
        model: The feature extractor model
        X_data: Images array, shape (N, 224, 224, 3), values in [0, 1]
        desc: Description for progress bar
    
    Returns:
        features: Array of shape (N, 1280)
    """
    features = []
    n_batches = (len(X_data) + BATCH_SIZE - 1) // BATCH_SIZE
    
    for i in tqdm(range(n_batches), desc=desc, unit="batch"):
        start = i * BATCH_SIZE
        end = min((i + 1) * BATCH_SIZE, len(X_data))
        batch = X_data[start:end]
        
        # MobileNetV2 preprocess_input expects [0, 255] range
        # Our data is [0, 1], so scale back to [0, 255] first
        batch_preprocessed = preprocess_input(batch * 255.0)
        
        # Extract features
        batch_features = model.predict(batch_preprocessed, verbose=0)
        features.append(batch_features)
    
    return np.concatenate(features, axis=0)


# ========================= MAIN PIPELINE =========================

def main():
    print("\n" + "="*60)
    print("  BRAIN TUMOR MRI - FEATURE EXTRACTION")
    print("  Using MobileNetV2 (Pretrained on ImageNet)")
    print("="*60)
    
    # Create output directory
    os.makedirs(FEATURES_DIR, exist_ok=True)
    
    # Step 1: Check preprocessed data exists
    print("\n[...] Loading preprocessed data...")
    required_files = ['X_train.npy', 'y_train.npy', 'X_val.npy', 'y_val.npy', 'X_test.npy', 'y_test.npy']
    
    for f in required_files:
        path = os.path.join(PREPROCESSED_DIR, f)
        if not os.path.exists(path):
            print(f"\n[✗] Required file not found: {path}")
            print("    Please run 01_data_preprocessing.py first!")
            sys.exit(1)
    
    # Load data
    X_train = np.load(os.path.join(PREPROCESSED_DIR, 'X_train.npy'))
    y_train = np.load(os.path.join(PREPROCESSED_DIR, 'y_train.npy'))
    X_val = np.load(os.path.join(PREPROCESSED_DIR, 'X_val.npy'))
    y_val = np.load(os.path.join(PREPROCESSED_DIR, 'y_val.npy'))
    X_test = np.load(os.path.join(PREPROCESSED_DIR, 'X_test.npy'))
    y_test = np.load(os.path.join(PREPROCESSED_DIR, 'y_test.npy'))
    
    print(f"[✓] Data loaded:")
    print(f"    Training:   {X_train.shape}")
    print(f"    Validation: {X_val.shape}")
    print(f"    Testing:    {X_test.shape}")
    
    # Step 2: Build feature extractor
    feature_extractor = create_feature_extractor()
    
    # Step 3: Extract features
    print("\n" + "-"*40)
    print("  Extracting Features")
    print("-"*40)
    
    # Training features
    print("\n--- Training Set ---")
    start_time = time.time()
    train_features = extract_features(feature_extractor, X_train, desc="Train features")
    train_time = time.time() - start_time
    print(f"[✓] Train features: {train_features.shape} (Time: {train_time:.1f}s)")
    
    # Validation features
    print("\n--- Validation Set ---")
    start_time = time.time()
    val_features = extract_features(feature_extractor, X_val, desc="Val features")
    val_time = time.time() - start_time
    print(f"[✓] Val features: {val_features.shape} (Time: {val_time:.1f}s)")
    
    # Test features
    print("\n--- Test Set ---")
    start_time = time.time()
    test_features = extract_features(feature_extractor, X_test, desc="Test features")
    test_time = time.time() - start_time
    print(f"[✓] Test features: {test_features.shape} (Time: {test_time:.1f}s)")
    
    total_time = train_time + val_time + test_time
    total_images = len(X_train) + len(X_val) + len(X_test)
    
    # Step 4: Save features
    print("\n" + "-"*40)
    print("  Saving Features")
    print("-"*40)
    
    np.save(os.path.join(FEATURES_DIR, 'train_features.npy'), train_features)
    np.save(os.path.join(FEATURES_DIR, 'train_labels.npy'), y_train)
    np.save(os.path.join(FEATURES_DIR, 'val_features.npy'), val_features)
    np.save(os.path.join(FEATURES_DIR, 'val_labels.npy'), y_val)
    np.save(os.path.join(FEATURES_DIR, 'test_features.npy'), test_features)
    np.save(os.path.join(FEATURES_DIR, 'test_labels.npy'), y_test)
    
    print(f"[✓] All features saved to {FEATURES_DIR}")
    
    # Step 5: Feature statistics
    print("\n" + "-"*40)
    print("  Feature Statistics")
    print("-"*40)
    print(f"  Feature dimension:       {train_features.shape[1]}")
    print(f"  Train feature range:     [{train_features.min():.4f}, {train_features.max():.4f}]")
    print(f"  Train feature mean:      {train_features.mean():.4f}")
    print(f"  Train feature std:       {train_features.std():.4f}")
    print(f"  Non-zero features (avg): {(train_features > 0).mean() * 100:.1f}%")
    
    # Summary
    print("\n" + "="*60)
    print("  FEATURE EXTRACTION COMPLETE ✓")
    print("="*60)
    print(f"  Model:              MobileNetV2 (ImageNet pretrained)")
    print(f"  Feature dimension:  {train_features.shape[1]}")
    print(f"  Total images:       {total_images}")
    print(f"  Total time:         {total_time:.1f}s ({total_images/total_time:.1f} img/s)")
    print(f"  Training features:  {train_features.shape}")
    print(f"  Validation features:{val_features.shape}")
    print(f"  Test features:      {test_features.shape}")
    print(f"\n  → Next step: Run 03_svm_training.py")
    print("="*60)


if __name__ == "__main__":
    main()

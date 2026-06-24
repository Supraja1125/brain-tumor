"""
=============================================================================
Step 1: Data Preprocessing & Validation
=============================================================================
Brain Tumor MRI Classification Project
- Loads images from Kaggle dataset directory structure
- Resizes to 224x224 for MobileNetV2 compatibility
- Creates train/validation/test splits (stratified)
- Applies data augmentation to training set
- Saves preprocessed arrays as .npy for fast loading
=============================================================================
"""

import os
import sys
import numpy as np
import cv2
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from tqdm import tqdm
import warnings
warnings.filterwarnings('ignore')

# ========================= CONFIGURATION =========================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATASET_DIR = os.path.join(BASE_DIR, "dataset")
TRAIN_DIR = os.path.join(DATASET_DIR, "Training")
TEST_DIR = os.path.join(DATASET_DIR, "Testing")
OUTPUT_DIR = os.path.join(BASE_DIR, "preprocessed_data")
RESULTS_DIR = os.path.join(BASE_DIR, "results")

IMG_SIZE = 224  # MobileNetV2 input size
VAL_SPLIT = 0.20  # 20% of training data for validation
RANDOM_STATE = 42

CLASS_NAMES = ['glioma', 'meningioma', 'notumor', 'pituitary']
CLASS_LABELS = {name: idx for idx, name in enumerate(CLASS_NAMES)}

# ========================= HELPER FUNCTIONS =========================

def create_directories():
    """Create output directories if they don't exist."""
    for d in [OUTPUT_DIR, RESULTS_DIR]:
        os.makedirs(d, exist_ok=True)
    print("[✓] Output directories created.")


def validate_dataset():
    """Validate that the dataset exists and has the expected structure."""
    print("\n" + "="*60)
    print("  DATASET VALIDATION")
    print("="*60)
    
    if not os.path.exists(DATASET_DIR):
        print(f"\n[✗] Dataset directory not found: {DATASET_DIR}")
        print("    Please download the dataset from:")
        print("    https://www.kaggle.com/datasets/masoudnickparvar/brain-tumor-mri-dataset")
        print(f"    Extract it to: {DATASET_DIR}")
        sys.exit(1)
    
    for split_name, split_dir in [("Training", TRAIN_DIR), ("Testing", TEST_DIR)]:
        if not os.path.exists(split_dir):
            print(f"\n[✗] {split_name} directory not found: {split_dir}")
            sys.exit(1)
        
        for cls in CLASS_NAMES:
            cls_dir = os.path.join(split_dir, cls)
            if not os.path.exists(cls_dir):
                # Try case-insensitive match
                actual_dirs = os.listdir(split_dir)
                matched = [d for d in actual_dirs if d.lower() == cls.lower()]
                if matched:
                    print(f"    [!] Found '{matched[0]}' instead of '{cls}' — will use it.")
                else:
                    print(f"\n[✗] Class directory not found: {cls_dir}")
                    print(f"    Available directories: {actual_dirs}")
                    sys.exit(1)
    
    print("[✓] Dataset structure validated successfully!")


def get_class_dir(base_dir, class_name):
    """Get the actual directory path, handling case sensitivity."""
    direct = os.path.join(base_dir, class_name)
    if os.path.exists(direct):
        return direct
    
    # Case-insensitive fallback
    for d in os.listdir(base_dir):
        if d.lower() == class_name.lower():
            return os.path.join(base_dir, d)
    
    return direct  # Will fail later with clear error


def load_images(data_dir, desc="Loading"):
    """Load and preprocess images from a directory structure."""
    images = []
    labels = []
    failed = 0
    
    total = sum(
        len([f for f in os.listdir(get_class_dir(data_dir, cls)) 
             if f.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp', '.tif', '.tiff'))])
        for cls in CLASS_NAMES
    )
    
    pbar = tqdm(total=total, desc=desc, unit="img")
    
    for class_name in CLASS_NAMES:
        class_dir = get_class_dir(data_dir, class_name)
        label = CLASS_LABELS[class_name]
        
        for img_file in os.listdir(class_dir):
            if not img_file.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp', '.tif', '.tiff')):
                continue
            
            img_path = os.path.join(class_dir, img_file)
            try:
                # Read image
                img = cv2.imread(img_path)
                if img is None:
                    failed += 1
                    pbar.update(1)
                    continue
                
                # Convert BGR to RGB
                img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                
                # Resize to 224x224
                img = cv2.resize(img, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_AREA)
                
                images.append(img)
                labels.append(label)
                
            except Exception as e:
                failed += 1
            
            pbar.update(1)
    
    pbar.close()
    
    if failed > 0:
        print(f"    [!] {failed} images failed to load.")
    
    return np.array(images, dtype=np.uint8), np.array(labels, dtype=np.int32)


def augment_image(image):
    """Apply random augmentation to a single image.
    
    Augmentations:
    - Random rotation (±15°)
    - Random horizontal flip (50% probability)
    - Random zoom (±10%)
    - Random brightness adjustment
    """
    h, w = image.shape[:2]
    augmented = image.copy()
    
    # Random rotation (±15 degrees)
    angle = np.random.uniform(-15, 15)
    M = cv2.getRotationMatrix2D((w // 2, h // 2), angle, 1.0)
    augmented = cv2.warpAffine(augmented, M, (w, h), borderMode=cv2.BORDER_REFLECT)
    
    # Random horizontal flip (50% probability)
    if np.random.random() > 0.5:
        augmented = cv2.flip(augmented, 1)
    
    # Random zoom (±10%)
    zoom_factor = np.random.uniform(0.9, 1.1)
    zh, zw = int(h * zoom_factor), int(w * zoom_factor)
    zoomed = cv2.resize(augmented, (zw, zh), interpolation=cv2.INTER_LINEAR)
    
    if zoom_factor > 1.0:
        # Crop center
        start_h = (zh - h) // 2
        start_w = (zw - w) // 2
        augmented = zoomed[start_h:start_h+h, start_w:start_w+w]
    else:
        # Pad
        pad_h = (h - zh) // 2
        pad_w = (w - zw) // 2
        augmented = np.zeros_like(image)
        augmented[pad_h:pad_h+zh, pad_w:pad_w+zw] = zoomed
    
    # Random brightness adjustment (±20%)
    brightness = np.random.uniform(0.8, 1.2)
    augmented = np.clip(augmented.astype(np.float32) * brightness, 0, 255).astype(np.uint8)
    
    return augmented


def apply_augmentation(X_train, y_train, augment_factor=1):
    """Apply augmentation to training data.
    
    Creates 'augment_factor' additional augmented copies of each image.
    """
    print(f"\n[...] Applying data augmentation (factor={augment_factor})...")
    
    augmented_images = []
    augmented_labels = []
    
    for i in tqdm(range(len(X_train)), desc="Augmenting", unit="img"):
        for _ in range(augment_factor):
            aug_img = augment_image(X_train[i])
            augmented_images.append(aug_img)
            augmented_labels.append(y_train[i])
    
    # Combine original + augmented
    X_combined = np.concatenate([X_train, np.array(augmented_images, dtype=np.uint8)])
    y_combined = np.concatenate([y_train, np.array(augmented_labels, dtype=np.int32)])
    
    # Shuffle
    indices = np.random.permutation(len(X_combined))
    X_combined = X_combined[indices]
    y_combined = y_combined[indices]
    
    print(f"[✓] Augmentation complete: {len(X_train)} → {len(X_combined)} images")
    
    return X_combined, y_combined


def plot_dataset_distribution(y_train, y_val, y_test):
    """Plot class distribution across splits."""
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    
    splits = {
        'Training': y_train,
        'Validation': y_val,
        'Testing': y_test
    }
    
    colors = ['#FF6B6B', '#4ECDC4', '#45B7D1', '#96CEB4']
    
    for ax, (name, labels) in zip(axes, splits.items()):
        counts = [np.sum(labels == i) for i in range(len(CLASS_NAMES))]
        bars = ax.bar(CLASS_NAMES, counts, color=colors, edgecolor='white', linewidth=1.5)
        ax.set_title(f'{name} Set Distribution', fontsize=14, fontweight='bold')
        ax.set_ylabel('Number of Images', fontsize=11)
        ax.set_xlabel('Tumor Type', fontsize=11)
        
        # Add count labels on bars
        for bar, count in zip(bars, counts):
            ax.text(bar.get_x() + bar.get_width()/2., bar.get_height() + 10,
                    str(count), ha='center', va='bottom', fontweight='bold', fontsize=11)
        
        ax.set_ylim(0, max(counts) * 1.15)
        ax.grid(axis='y', alpha=0.3)
    
    plt.suptitle('Dataset Class Distribution', fontsize=16, fontweight='bold', y=1.02)
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, 'dataset_distribution.png'), dpi=150, bbox_inches='tight')
    plt.close()
    print(f"[✓] Distribution plot saved to results/dataset_distribution.png")


def plot_sample_images(X_data, y_data, n_per_class=4):
    """Plot sample images from each class."""
    fig, axes = plt.subplots(len(CLASS_NAMES), n_per_class, figsize=(3*n_per_class, 3*len(CLASS_NAMES)))
    
    for i, class_name in enumerate(CLASS_NAMES):
        class_indices = np.where(y_data == i)[0]
        selected = np.random.choice(class_indices, min(n_per_class, len(class_indices)), replace=False)
        
        for j, idx in enumerate(selected):
            axes[i, j].imshow(X_data[idx])
            axes[i, j].axis('off')
            if j == 0:
                axes[i, j].set_ylabel(class_name.capitalize(), fontsize=12, fontweight='bold',
                                       rotation=90, labelpad=10)
                axes[i, j].yaxis.set_visible(True)
                axes[i, j].set_yticks([])
    
    plt.suptitle('Sample MRI Images from Each Class', fontsize=16, fontweight='bold', y=1.01)
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, 'sample_images.png'), dpi=150, bbox_inches='tight')
    plt.close()
    print(f"[✓] Sample images saved to results/sample_images.png")


# ========================= MAIN PIPELINE =========================

def main():
    print("\n" + "="*60)
    print("  BRAIN TUMOR MRI - DATA PREPROCESSING")
    print("  MobileNet + SVM + Grad-CAM Project")
    print("="*60)
    
    # Step 0: Create directories
    create_directories()
    
    # Step 1: Validate dataset
    validate_dataset()
    
    # Step 2: Load training data
    print("\n" + "-"*40)
    print("  Loading Training Data")
    print("-"*40)
    X_train_full, y_train_full = load_images(TRAIN_DIR, desc="Loading training images")
    print(f"[✓] Training data: {X_train_full.shape} ({len(X_train_full)} images)")
    
    # Step 3: Load test data
    print("\n" + "-"*40)
    print("  Loading Test Data")
    print("-"*40)
    X_test, y_test = load_images(TEST_DIR, desc="Loading test images")
    print(f"[✓] Test data: {X_test.shape} ({len(X_test)} images)")
    
    # Step 4: Create train/validation split (stratified)
    print("\n" + "-"*40)
    print("  Creating Train/Validation Split")
    print("-"*40)
    X_train, X_val, y_train, y_val = train_test_split(
        X_train_full, y_train_full,
        test_size=VAL_SPLIT,
        random_state=RANDOM_STATE,
        stratify=y_train_full
    )
    print(f"[✓] Training set:   {X_train.shape[0]} images")
    print(f"[✓] Validation set: {X_val.shape[0]} images")
    print(f"[✓] Test set:       {X_test.shape[0]} images")
    
    # Step 5: Apply data augmentation to training data
    X_train_aug, y_train_aug = apply_augmentation(X_train, y_train, augment_factor=1)
    
    # Step 6: Print class distribution
    print("\n" + "-"*40)
    print("  Class Distribution Summary")
    print("-"*40)
    for split_name, labels in [("Train (augmented)", y_train_aug), ("Validation", y_val), ("Test", y_test)]:
        print(f"\n  {split_name}:")
        for i, cls in enumerate(CLASS_NAMES):
            count = np.sum(labels == i)
            pct = count / len(labels) * 100
            print(f"    {cls:15s}: {count:5d} ({pct:.1f}%)")
    
    # Step 7: Generate visualizations
    print("\n" + "-"*40)
    print("  Generating Visualizations")
    print("-"*40)
    plot_dataset_distribution(y_train_aug, y_val, y_test)
    plot_sample_images(X_train_full, y_train_full)
    
    # Step 8: Save preprocessed data
    print("\n" + "-"*40)
    print("  Saving Preprocessed Data")
    print("-"*40)
    
    # Normalize to [0, 1] float32 for MobileNet
    X_train_norm = X_train_aug.astype(np.float32) / 255.0
    X_val_norm = X_val.astype(np.float32) / 255.0
    X_test_norm = X_test.astype(np.float32) / 255.0
    
    np.save(os.path.join(OUTPUT_DIR, 'X_train.npy'), X_train_norm)
    np.save(os.path.join(OUTPUT_DIR, 'y_train.npy'), y_train_aug)
    np.save(os.path.join(OUTPUT_DIR, 'X_val.npy'), X_val_norm)
    np.save(os.path.join(OUTPUT_DIR, 'y_val.npy'), y_val)
    np.save(os.path.join(OUTPUT_DIR, 'X_test.npy'), X_test_norm)
    np.save(os.path.join(OUTPUT_DIR, 'y_test.npy'), y_test)
    
    # Calculate sizes
    total_size = sum(
        os.path.getsize(os.path.join(OUTPUT_DIR, f))
        for f in os.listdir(OUTPUT_DIR) if f.endswith('.npy')
    ) / (1024**3)
    
    print(f"[✓] All data saved to {OUTPUT_DIR}")
    print(f"[✓] Total disk usage: {total_size:.2f} GB")
    
    # Summary
    print("\n" + "="*60)
    print("  PREPROCESSING COMPLETE ✓")
    print("="*60)
    print(f"  Training images (augmented): {len(X_train_aug)}")
    print(f"  Validation images:           {len(X_val)}")
    print(f"  Test images:                 {len(X_test)}")
    print(f"  Image size:                  {IMG_SIZE}x{IMG_SIZE}x3")
    print(f"  Pixel range:                 [0.0, 1.0]")
    print(f"\n  → Next step: Run 02_feature_extraction.py")
    print("="*60)


if __name__ == "__main__":
    main()

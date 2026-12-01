import os
import random
import numpy as np
import tensorflow as tf
from pathlib import Path
from collections import Counter

# ---------------------------------------------------------
# 1. STRATIFIED DATA SPLITTING
# ---------------------------------------------------------
def get_stratified_splits(data_dir, train_ratio=0.70, val_ratio=0.15, test_ratio=0.15):
    """
    Splits file paths into train, val, and test sets while maintaining class distribution.
    """
    data_dir = Path(data_dir)
    classes = ['cardboard', 'glass', 'metal', 'paper', 'plastic', 'trash']
    
    train_files, val_files, test_files = [], [], []
    train_labels, val_labels, test_labels = [], [], []
    
    # Set seed for reproducibility
    random.seed(42)
    
    for cls_idx, cls_name in enumerate(classes):
        cls_dir = data_dir / cls_name
        # Get all valid image paths
        files = list(cls_dir.glob('*.jpg')) + list(cls_dir.glob('*.jpeg')) + list(cls_dir.glob('*.png'))
        files = [str(f) for f in files]
        random.shuffle(files)
        
        total = len(files)
        train_end = int(total * train_ratio)
        val_end = int(total * (train_ratio + val_ratio))
        
        # Slice the list
        train_files.extend(files[:train_end])
        val_files.extend(files[train_end:val_end])
        test_files.extend(files[val_end:])
        
        # Assign labels
        train_labels.extend([cls_idx] * len(files[:train_end]))
        val_labels.extend([cls_idx] * len(files[train_end:val_end]))
        test_labels.extend([cls_idx] * len(files[val_end:]))
        
    print("=== SPLIT SUMMARY ===")
    print(f"Train: {len(train_files)} images")
    print(f"Val:   {len(val_files)} images")
    print(f"Test:  {len(test_files)} images")
    
    return (train_files, train_labels), (val_files, val_labels), (test_files, test_labels)


# ---------------------------------------------------------
# 2. TF.DATA PIPELINE BUILDER
# ---------------------------------------------------------
def build_tf_dataset(files, labels, num_classes=6, batch_size=32, img_size=(224, 224), is_training=False):
    """
    Creates a highly optimized tf.data.Dataset with optional augmentation and correct normalization.
    """
    # Define augmentations (Only applied if is_training=True)
    data_augmentation = tf.keras.Sequential([
        tf.keras.layers.RandomFlip("horizontal"),
        tf.keras.layers.RandomRotation(0.15),
        tf.keras.layers.RandomZoom(0.15),
        tf.keras.layers.RandomBrightness(0.15),
        tf.keras.layers.RandomContrast(0.15)
    ])

    def load_and_preprocess_image(path, label):
        # Read and decode image
        img = tf.io.read_file(path)
        img = tf.image.decode_image(img, channels=3, expand_animations=False)
        img = tf.image.resize(img, img_size)
        
        # APPLY AUGMENTATION (Training only)
        if is_training:
            img = data_augmentation(img)
            
        # Note: Normalization depends on the model.
        # We will leave it as [0, 255] here. 
        # The model script will apply the specific preprocess_input.
        return img, label

    # Create dataset from tensors
    dataset = tf.data.Dataset.from_tensor_slices((files, labels))
    
    # Shuffle only training data
    if is_training:
        dataset = dataset.shuffle(buffer_size=1000, seed=42)
        
    # Map loading function (use parallel processing for speed)
    dataset = dataset.map(load_and_preprocess_image, num_parallel_calls=tf.data.AUTOTUNE)
    
    # Batch and prefetch for performance
    dataset = dataset.batch(batch_size)
    dataset = dataset.prefetch(buffer_size=tf.data.AUTOTUNE)
    
    return dataset

# ---------------------------------------------------------
# 3. CALCULATE CLASS WEIGHTS (For Imbalanced Data)
# ---------------------------------------------------------
def calculate_class_weights(train_labels, num_classes=6):
    """
    Calculates weights to penalize the model for misclassifying rare classes (like Trash).
    """
    class_counts = Counter(train_labels)
    total_samples = len(train_labels)
    
    class_weights = {}
    for i in range(num_classes):
        # Formula: (Total Samples) / (Number of Classes * Count of this class)
        weight = total_samples / (num_classes * class_counts[i])
        class_weights[i] = weight
        
    print("\n=== CLASS WEIGHTS ===")
    classes = ['cardboard', 'glass', 'metal', 'paper', 'plastic', 'trash']
    for i, cls_name in enumerate(classes):
        print(f"{cls_name.capitalize():10}: {class_weights[i]:.4f}")
        
    return class_weights
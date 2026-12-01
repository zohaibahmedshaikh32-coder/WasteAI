import tensorflow as tf
from tensorflow.keras import layers, models, optimizers

def build_custom_cnn(input_shape=(224, 224, 3), num_classes=6):
    """
    Builds a Convolutional Neural Network from scratch.
    """
    model = models.Sequential([
        # --- Block 1 ---
        layers.Conv2D(32, (3, 3), padding='same', input_shape=input_shape),
        layers.BatchNormalization(),
        layers.Activation('relu'),
        layers.MaxPooling2D((2, 2)),
        
        # --- Block 2 ---
        layers.Conv2D(64, (3, 3), padding='same'),
        layers.BatchNormalization(),
        layers.Activation('relu'),
        layers.MaxPooling2D((2, 2)),
        
        # --- Block 3 ---
        layers.Conv2D(128, (3, 3), padding='same'),
        layers.BatchNormalization(),
        layers.Activation('relu'),
        layers.MaxPooling2D((2, 2)),
        
        # --- Block 4 ---
        layers.Conv2D(256, (3, 3), padding='same'),
        layers.BatchNormalization(),
        layers.Activation('relu'),
        layers.MaxPooling2D((2, 2)),
        
        # --- Classification Head ---
        layers.GlobalAveragePooling2D(), # Better than Flatten for reducing parameters
        layers.Dense(256, activation='relu'),
        layers.Dropout(0.5), # 50% dropout to prevent overfitting
        layers.Dense(num_classes, activation='softmax') # Softmax for multi-class
    ])
    
    return model

if __name__ == "__main__":
    # Test the architecture
    model = build_custom_cnn()
    model.summary()
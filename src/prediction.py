import numpy as np
import tensorflow as tf
from PIL import Image
import io

CLASS_NAMES = ['Cardboard', 'Glass', 'Metal', 'Paper', 'Plastic', 'Trash']

def load_model(model_name):
    """Loads the specified model from the models directory."""
    if model_name == "Custom CNN":
        return tf.keras.models.load_model("models/custom_cnn_final.keras") # Updated
    elif model_name == "MobileNetV2":
        return tf.keras.models.load_model("models/mobilenetv2.keras")
    elif model_name == "ResNet50":
        return tf.keras.models.load_model("models/resnet50.keras")

def preprocess_image(image_file, model_name):
    """
    Takes an uploaded file, resizes it, and applies the correct preprocessing
    based on which model is being used.
    """
    # Read image
    img = Image.open(image_file).convert('RGB')
    img = img.resize((224, 224))
    
    # Convert to numpy array
    img_array = np.array(img, dtype=np.float32)
    img_array = np.expand_dims(img_array, axis=0) # Shape: (1, 224, 224, 3)
    
    # Apply model-specific preprocessing
    if model_name == "Custom CNN":
        img_array = img_array / 255.0
    elif model_name == "MobileNetV2":
        img_array = tf.keras.applications.mobilenet_v2.preprocess_input(img_array)
    elif model_name == "ResNet50":
        img_array = tf.keras.applications.resnet50.preprocess_input(img_array)
        
    return img_array, img

def predict(model, processed_img):
    """Runs the prediction and returns the class and confidence."""
    predictions = model.predict(processed_img)[0]
    
    # Get the index of the highest probability
    predicted_class_idx = np.argmax(predictions)
    predicted_class = CLASS_NAMES[predicted_class_idx]
    confidence = predictions[predicted_class_idx] * 100
    
    # Get Top 3 for advanced feature
    top3_idx = np.argsort(predictions)[-3:][::-1]
    top3 = [(CLASS_NAMES[i], predictions[i] * 100) for i in top3_idx]
    
    return predicted_class, confidence, predictions, top3
try:
    import tensorflow as tf
except ImportError:
    tf = None

import numpy as np
from PIL import Image
from disease_data import CLASS_NAMES
import random

def load_plant_model(model_path='plant_disease_model.keras'):
    """
    Load the trained model. If not found or TF missing, return None/Dummy.
    """
    if tf is None:
        print("TensorFlow not installed. UI will run in mock mode.")
        return "mock_model"
        
    try:
        model = tf.keras.models.load_model(model_path)
        print(f"Model loaded from {model_path}")
        return model
    except Exception as e:
        print(f"Error loading model: {e}")
        print("Creating a dummy model for demonstration...")
        # Create a simple MobileNetV2 based dummy model if no model exists
        base_model = tf.keras.applications.MobileNetV2(input_shape=(224, 224, 3), include_top=False, weights=None)
        x = tf.keras.layers.GlobalAveragePooling2D()(base_model.output)
        output = tf.keras.layers.Dense(len(CLASS_NAMES), activation='softmax')(x)
        model = tf.keras.Model(inputs=base_model.input, outputs=output)
        return model

def predict_disease(model, image_file):
    """
    Predict the disease from an uploaded image file.
    """
    if model == "mock_model" or tf is None:
        # Mock prediction for demo if TF is missing
        label = random.choice(CLASS_NAMES)
        confidence = random.uniform(0.8, 0.99)
        return label, confidence

    # Load and preprocess the image
    img = Image.open(image_file).convert('RGB')
    img = img.resize((224, 224))
    img_array = np.array(img) / 255.0
    img_array = np.expand_dims(img_array, axis=0)

    # Predict
    predictions = model.predict(img_array)
    index = np.argmax(predictions)
    confidence = predictions[0][index]
    
    return CLASS_NAMES[index], float(confidence)

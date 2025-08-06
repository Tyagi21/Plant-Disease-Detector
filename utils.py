import numpy as np
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image
import os

# Load the model and class indices
MODEL_PATH = "model/plant_disease_custom.h5"
CLASS_INDICES_PATH = "class_indices.npy"

model = load_model(MODEL_PATH)
class_indices = np.load(CLASS_INDICES_PATH, allow_pickle=True).item()
CLASS_NAMES = list(class_indices.keys())

def predict_image(img_path):
    # Resize image to (224, 224) as required by the model
    img = image.load_img(img_path, target_size=(224, 224))
    img_array = image.img_to_array(img)
    img_array = np.expand_dims(img_array, axis=0) / 255.0  # Normalize

    predictions = model.predict(img_array)
    predicted_index = np.argmax(predictions)
    predicted_label = CLASS_NAMES[predicted_index]
    confidence = float(np.max(predictions))

    return predicted_label, confidence

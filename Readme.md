# Plant Disease Detection Web App 🌿

A deep learning-powered web application for detecting plant diseases from leaf images. Built using a custom-trained TensorFlow/Keras model and deployed with Streamlit, this tool provides a simple interface to upload images and get instant predictions.

---


## Key Features

- Detects 3 types of plant conditions:
  - **Pepper__bell___Bacterial_spot**
  - **Tomato__Target_Spot**
  - **Potato___healthy**
- Uses a custom-trained CNN model (.h5)
- Upload any plant leaf image (JPG/PNG)
- Shows predicted disease and confidence level
- Clean Streamlit frontend

---


## Project Structure

plant_disease_detector
 - app.py # **Streamlit web app**
 - utils.py # **Prediction logic**
 - model
      - plant_disease_custom.h5 # **Trained model**
 - class_indices.npy # **Class index mapping**
 - sample_input # **Sample test images**
 - README.md # **Project description**

---


## Model Details

- Model Type: Convolutional Neural Network (CNN)
- Framework: TensorFlow / Keras
- Input Shape: 256x256x3
- Dataset: Custom-trained using selected categories from PlantVillage
- Output: Softmax layer giving class probabilities
- Format: Saved as `.h5` file (HDF5 format)


---


## Setup Instructions

1. **Install Dependencies**
    ``` bash
    pip install streamlit tensorflow pillow numpy
    ```
2. **Run the app**
   ``` bash
   streamlit run app.py
   ```


---


# Sample Predictions
- You can use images from the **sample_input** folder or your own test images.


## How to Use

- Run the Streamlit app.

- Upload a clear image of a plant leaf (JPG or PNG).

- Click Submit.

- View the predicted disease and confidence level.


---


## Requirements

- Python 3.7+
- Streamlit
- TensorFlow
- NumPy
- Pillow


---
 

##  Author

**Arpit Tyagi**  
**B.Tech CSE (Data Science)** | 
**Aviation & AI Enthusiast**  
**GitHub: @Tyagi21**

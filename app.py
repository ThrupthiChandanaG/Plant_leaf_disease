import streamlit as st
import numpy as np
import tensorflow as tf
import os
import gdown
from PIL import Image

# -----------------------------------
# Google Drive Model Download (.keras)
# -----------------------------------
file_id = "1UVEhPRDJfnzdNcQg8p5U_rzyLlCOUO-E"
model_path = "trained_plant_disease_model.keras"

# Correct direct download URL
file_url = f"https://drive.google.com/uc?id={file_id}"

# Download model if not exists
if not os.path.exists(model_path):
    st.warning("Downloading model from Google Drive... Please wait ⏳")
    gdown.download(file_url, model_path, quiet=False)

# -----------------------------------
# Load Model (cached)
# -----------------------------------
@st.cache_resource
def load_model():
    return tf.keras.models.load_model(model_path)

model = load_model()

# -----------------------------------
# Prediction Function
# -----------------------------------
def model_prediction(uploaded_file):
    image = tf.keras.preprocessing.image.load_img(uploaded_file, target_size=(128, 128))
    input_arr = tf.keras.preprocessing.image.img_to_array(image)
    input_arr = np.array([input_arr])  # Convert to batch
    predictions = model.predict(input_arr)
    return np.argmax(predictions)

# -----------------------------------
# Sidebar
# -----------------------------------
st.sidebar.title("Plant Disease Detection System")
app_mode = st.sidebar.selectbox("Select Page", ["HOME", "DISEASE RECOGNITION"])

# -----------------------------------
# Optional Banner Image
# -----------------------------------
try:
    banner = Image.open("Disease.png")
    st.image(banner, use_column_width=True)
except:
    pass

# -----------------------------------
# HOME Page
# -----------------------------------
if app_mode == "HOME":
    st.markdown(
        "<h1 style='text-align: center;'>Plant Disease Detection System for Sustainable Agriculture</h1>",
        unsafe_allow_html=True
    )
    st.write("Go to **DISEASE RECOGNITION** page and upload a leaf image.")

# -----------------------------------
# DISEASE RECOGNITION Page
# -----------------------------------
elif app_mode == "DISEASE RECOGNITION":
    st.header("Disease Recognition")

    test_image = st.file_uploader("Choose an Image:", type=["jpg", "jpeg", "png"])

    if test_image is not None:
        st.image(test_image, use_column_width=True)

    if st.button("Predict"):
        if test_image is None:
            st.error("Please upload an image first!")
        else:
            st.snow()
            st.write("Our Prediction:")

            result_index = model_prediction(test_image)

            # Labels (your dataset classes)
            class_name = ["Early_Blight", "Healthy", "Late_Blight"]

            st.success(f"Model is Predicting it's a: {class_name[result_index]}")

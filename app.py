import streamlit as st
import tensorflow as tf
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image
import numpy as np

# Load the model
model = load_model('notebooks/custom_cnn_best.h5')

# Class labels
classes = ['animal fish',
 'animal fish bass',
 'fish sea_food black_sea_sprat',
 'fish sea_food gilt_head_bream',
 'fish sea_food hourse_mackerel',
 'fish sea_food red_mullet',
 'fish sea_food red_sea_bream',
 'fish sea_food sea_bass',
 'fish sea_food shrimp',
 'fish sea_food striped_red_mullet',
 'fish sea_food trout']


st.title('Brain Tumor Classification')
uploaded_file = st.file_uploader("Upload a Brain MRI Image", type = ['jpg','jpeg','png'])

if uploaded_file:
    
    img = image.load_img(uploaded_file, target_size = (224,224))

    img_array = image.img_to_array(img)/255.0

    # basically add a extra dimension to the front of the input array (224,224,3) -> (batch_size, 224,224,3) input taken by the model
    img_array = np.expand_dims(img_array,axis=0)

    predicted = model.predict(img_array)

    predicted_class = np.argmax(predicted)

    predicted_val = np.max(predicted)

    st.image(img, caption='Uploaded Image', use_column_width = True)

    st.write(f"Predicted Tumor Type : {classes[predicted_class]}")

    st.write(f"Prediction Value : {predicted_val:.2f}")
    
    st.write(f"Prediction probabilities : {predicted}")

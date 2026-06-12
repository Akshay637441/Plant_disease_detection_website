import streamlit as st
import tensorflow as tf
from PIL import Image
import numpy as np

from disease_data import disease_details

st.set_page_config(
    page_title="Plant Disease Detection",
    layout="wide"
)

model = tf.keras.models.load_model(
    "plant_disease_model.keras"
)

class_names = [
    'Pepper,_bell___Bacterial_spot',
    'Pepper,_bell___healthy',
    'Potato___Early_blight',
    'Potato___Late_blight',
    'Potato___healthy',
    'Tomato___Bacterial_spot',
    'Tomato___Early_blight',
    'Tomato___Late_blight',
    'Tomato___Leaf_Mold',
    'Tomato___Septoria_leaf_spot',
    'Tomato___Spider_mites Two-spotted_spider_mite',
    'Tomato___Target_Spot',
    'Tomato___Tomato_Yellow_Leaf_Curl_Virus',
    'Tomato___Tomato_mosaic_virus',
    'Tomato___healthy'
]



st.markdown(
    """
    <h1 style='text-align:center;color:green;'>
     Plant Disease Detection System
    </h1>
    """,
    unsafe_allow_html=True
)

st.markdown(
    """
    <h3 style='text-align:center;color:gray;'>
    Upload a leaf image and identify plant diseases instantly
    </h3>
    """,
    unsafe_allow_html=True
)

st.write("")

left, center, right = st.columns([1,2,1])

with center:

    uploaded_file = st.file_uploader(
        "Upload Leaf Image",
        type=["jpg", "jpeg", "png"]
    )

if uploaded_file is not None:

    image = Image.open(uploaded_file)
    image = image.convert("RGB")

    img = image.resize((128,128))

    img_array = np.array(img)
    img_array = img_array / 255.0
    img_array = np.expand_dims(img_array, axis=0)

    prediction = model.predict(img_array, verbose=0)

    predicted_index = np.argmax(prediction)

    predicted_class = class_names[predicted_index]

    confidence = np.max(prediction) * 100

    clean_name = predicted_class.replace("___", " - ")
    clean_name = clean_name.replace("_", " ")

    space1, col1, col2, space2 = st.columns([0.3,1.3,1.7,0.3])

    with col1:

        st.image(
            image,
            width=650
        )

    with col2:

        details = disease_details[predicted_class]

        st.markdown(
            f"""
            <h1 style='color:green'>
            {clean_name}
            </h1>
            """,
            unsafe_allow_html=True
        )

        st.markdown("### Description")
        st.write(details["description"])

        st.markdown("### Common Symptoms")
        st.write(details["symptoms"])

        st.markdown("### Possible Causes")
        st.write(details["causes"])

        st.markdown("### Recommended Preventive Measures")
        st.write(details["prevention"])

        st.markdown(
            f"""
            ### Confidence Score: {confidence:.2f}%
            """
        )
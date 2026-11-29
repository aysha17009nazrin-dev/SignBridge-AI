
import streamlit as st
import numpy as np
import tensorflow as tf
import json
import pandas as pd
import matplotlib.pyplot as plt
from PIL import Image, ImageOps

# -----------------------------------------
# 1. PAGE CONFIGURATION
# -----------------------------------------

st.set_page_config(
    page_title="SignBridge AI",
    page_icon="🤟",
    layout="wide"
)

# -----------------------------------------
# 2. CUSTOM WEBSITE THEME
# -----------------------------------------

st.markdown("""
<style>

.stApp {
    background-color: #F2F6FA;
    color: #263747;
}

.main .block-container {
    max-width: 1100px;
    padding-top: 2rem;
    padding-bottom: 3rem;
}

h1, h2, h3 {
    color: #183B56;
}

.stButton > button {
    background-color: #245B7A;
    color: white;
    border-radius: 10px;
    border: none;
    padding: 0.6rem 1.2rem;
}

.stButton > button:hover {
    background-color: #347FA3;
    color: white;
}

div[data-testid="stMetric"] {
    background-color: #E1EDF5;
    padding: 18px;
    border-radius: 12px;
}

hr {
    border-color: #C9D9E5;
}

</style>
""", unsafe_allow_html=True)

# -----------------------------------------
# 3. LOAD TRAINED CNN MODEL
# -----------------------------------------

@st.cache_resource
def load_model():
    return tf.keras.models.load_model(
        "signbridge_asl_model.keras"
    )

@st.cache_data
def load_classes():
    with open(
        "class_names.json",
        "r"
    ) as file:
        return json.load(file)

model = load_model()
class_names = load_classes()

# -----------------------------------------
# 4. APPLICATION TITLE
# -----------------------------------------

st.title("🤟 SignBridge AI")

st.subheader(
    "AI-Based Sign Language Recognition and Learning System"
)

st.write(
    "SignBridge AI uses Artificial Intelligence and "
    "Convolutional Neural Networks to recognise "
    "ASL alphabet hand gestures from images."
)

st.info(
    "This educational prototype recognises static "
    "ASL alphabet gestures and selected additional classes. "
    "It does not translate complete sign language conversations."
)

st.divider()

# -----------------------------------------
# 5. APPLICATION SECTIONS
# -----------------------------------------

tab1, tab2, tab3, tab4 = st.tabs([
    "Image Recognition",
    "Sign-to-Text",
    "Learn ASL",
    "Project Information"
])

# -----------------------------------------
# 6. IMAGE RECOGNITION
# -----------------------------------------

with tab1:

    st.header("ASL Image Recognition")

    st.write("Upload an image of an ASL hand gesture.")

    uploaded_file = st.file_uploader(
        "Choose a hand gesture image",
        type=["jpg", "jpeg", "png"]
    )

    if uploaded_file is not None:

        image = Image.open(uploaded_file)
        image = ImageOps.exif_transpose(image).convert("RGB")

        st.image(
            image,
            caption="Uploaded Hand Gesture",
            width=300
        )

        if st.button("Recognise Gesture"):

            resized_image = image.resize((64, 64))

            image_array = np.array(resized_image).astype("float32")/255.0

            image_array = np.expand_dims(
                image_array,
                axis=0
            )

            prediction = model.predict(
                image_array,
                verbose=0
            )

            predicted_index = np.argmax(prediction[0])

            predicted_class = class_names[predicted_index]

            confidence = float(
                prediction[0][predicted_index]
            ) * 100

            st.session_state["last_prediction"] = predicted_class

            st.success(
                f"Predicted ASL Class: {predicted_class}"
            )

            st.metric(
                "Prediction Confidence",
                f"{confidence:.2f}%"
            )

            st.caption(
                "Confidence is the model's predicted probability "
                "for the selected class, not a guarantee of correctness."
            )

# -----------------------------------------
# 7. SIGN-TO-TEXT WORD BUILDER
# -----------------------------------------

with tab2:

    st.header("Sign-to-Text Word Builder")

    st.write(
        "Recognise individual ASL alphabet gestures "
        "and combine them to form text."
    )

    if "word" not in st.session_state:
        st.session_state["word"] = ""

    last_prediction = st.session_state.get(
        "last_prediction"
    )

    if last_prediction is not None:

        st.write(
            f"Last recognised class: **{last_prediction}**"
        )

        if st.button("Add Recognised Sign"):

            if last_prediction in class_names[:26]:
                st.session_state["word"] += last_prediction

            elif last_prediction == "space":
                st.session_state["word"] += " "

            elif last_prediction == "del":
                st.session_state["word"] = (
                    st.session_state["word"][:-1]
                )

    st.subheader("Your Text")

    st.text_area(
        "Constructed text",
        value=st.session_state["word"],
        height=100,
        disabled=True
    )

    col1, col2 = st.columns(2)

    with col1:
        if st.button("Clear Text"):
            st.session_state["word"] = ""
            st.rerun()

    with col2:
        st.caption(
            "Recognise a gesture in the Image Recognition section first."
        )

# -----------------------------------------
# 8. LEARN ASL
# -----------------------------------------

with tab3:

    st.header("Learn the ASL Alphabet")

    st.write(
        "Explore the 26 alphabet classes included "
        "in the training dataset."
    )

    alphabet = list("ABCDEFGHIJKLMNOPQRSTUVWXYZ")

    alphabet_df = pd.DataFrame({
        "ASL Alphabet": alphabet
    })

    st.dataframe(
        alphabet_df,
        use_container_width=True,
        hide_index=True
    )

    st.subheader("Additional Classes")

    st.write("**del:** Represents the delete gesture class.")
    st.write("**nothing:** Represents the nothing class.")
    st.write("**space:** Represents the space gesture class.")

# -----------------------------------------
# 9. PROJECT INFORMATION
# -----------------------------------------

with tab4:

    st.header("Dataset Overview")

    col1, col2, col3 = st.columns(3)

    col1.metric("Total Images", "87,000")
    col2.metric("Total Classes", "29")
    col3.metric("Image Size", "64 × 64")

    st.write("**Training images:** 69,600")
    st.write("**Validation images:** 17,400")
    st.write("**Dataset source:** Kaggle ASL Alphabet Dataset")

    st.divider()

    st.header("Model Information")

    st.write("**Algorithm:** Convolutional Neural Network (CNN)")
    st.write("**Framework:** TensorFlow and Keras")
    st.write("**Optimizer:** Adam")
    st.write("**Loss Function:** Sparse Categorical Crossentropy")
    st.write("**Training Epochs:** 3")
    st.write("**Validation Accuracy:** 99.38%")

    st.caption(
        "Validation accuracy was measured using the validation "
        "portion of the training dataset. It does not guarantee "
        "the same accuracy on new real-world images."
    )

    st.divider()

    st.header("About the Project")

    st.write(
        "SignBridge AI is designed to demonstrate how "
        "Artificial Intelligence can assist in recognising "
        "static sign language alphabet gestures."
    )

    st.write("**Programming Language:** Python")
    st.write("**Libraries:** TensorFlow, Keras, NumPy, Pandas, Matplotlib and Streamlit")
    st.write("**AI Technique:** Image Classification using CNN")

    st.write(
        "**Objective:** To develop an image recognition "
        "system that identifies ASL alphabet gestures "
        "and converts recognised letters into text."
    )

    st.caption(
        "SignBridge AI | CBSE Class XII AI Project"
    )

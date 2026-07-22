"""
Streamlit app for the plant species + disease detector.

Run with:
    streamlit run app.py

Expects saved_model/plant_model.keras and saved_model/class_names.json
to exist (produced by train.py).
"""

import json
import numpy as np
import streamlit as st
import tensorflow as tf
from PIL import Image

from model import IMG_SIZE
from dataset_setup import parse_label

MODEL_PATH = 'saved_model/plant_model.keras'
CLASS_NAMES_PATH = 'saved_model/class_names.json'


@st.cache_resource
def load_model_and_classes():
    model = tf.keras.models.load_model(MODEL_PATH)
    with open(CLASS_NAMES_PATH) as f:
        class_names = json.load(f)
    return model, class_names


def preprocess_image(img: Image.Image):
    img = img.convert('RGB').resize(IMG_SIZE)
    arr = np.array(img, dtype=np.float32)
    arr = np.expand_dims(arr, axis=0)  # batch dim
    return arr


def main():
    st.set_page_config(page_title='Plant Species & Disease Detector', page_icon='🌿')
    st.title('🌿 Plant Species & Disease Detector')
    st.write('Upload a photo of a leaf to identify the plant species and detect disease.')

    try:
        model, class_names = load_model_and_classes()
    except Exception as e:
        st.error(
            'Could not load the trained model. Make sure you have run '
            'train.py first, which creates saved_model/plant_model.keras '
            'and saved_model/class_names.json.\n\n'
            f'Details: {e}'
        )
        return

    uploaded_file = st.file_uploader(
        'Choose a leaf image', type=['jpg', 'jpeg', 'png']
    )

    if uploaded_file is not None:
        img = Image.open(uploaded_file)
        st.image(img, caption='Uploaded image', use_container_width=True)

        with st.spinner('Analyzing...'):
            arr = preprocess_image(img)
            preds = model.predict(arr, verbose=0)[0]

        top_indices = preds.argsort()[-3:][::-1]  # top 3

        best_idx = top_indices[0]
        species, condition = parse_label(class_names[best_idx])
        confidence = preds[best_idx] * 100

        st.subheader('Result')
        st.markdown(f"**Species:** {species}")
        if condition.lower() == 'healthy':
            st.success(f"**Status:** Healthy ({confidence:.1f}% confidence)")
        else:
            st.warning(f"**Disease detected:** {condition} ({confidence:.1f}% confidence)")

        with st.expander('Top 3 predictions'):
            for idx in top_indices:
                sp, cond = parse_label(class_names[idx])
                st.write(f"- {sp} — {cond}: {preds[idx] * 100:.1f}%")


if __name__ == '__main__':
    main()

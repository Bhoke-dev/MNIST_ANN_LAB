
import streamlit as st
import numpy as np
import tensorflow as tf
from streamlit_drawable_canvas import st_canvas
from PIL import Image

# Configure the application
st.set_page_config(
    page_title="Handwritten Digit Recognition",
    page_icon="✍️",
    layout="wide"
)

# Application heading
st.title("✍️ Handwritten Digit Recognition")
st.write(
    "Draw a digit between 0 and 9, "
    "and let our Artificial Neural Network recognize it."
)

st.divider()

# Drawing canvas
st.subheader("Draw your handwritten digit")

canvas_result = st_canvas(
    fill_color="rgba(255, 255, 255, 1)",
    stroke_width=15,
    stroke_color="#000000",
    background_color="#FFFFFF",
    height=280,
    width=280,
    drawing_mode="freedraw",
    key="digit_canvas"
)

# Prediction section
st.divider()
st.subheader("Digit recognition")

if st.button("Predict Digit"):
    if canvas_result.image_data is not None:
        st.info("Your drawing has been captured.")
    else:
        st.warning("Please draw a digit first.")


import streamlit as st
import numpy as np
import tensorflow as tf
from streamlit_drawable_canvas import st_canvas
from PIL import Image, ImageOps

# Configure application
st.set_page_config(
    page_title="Handwritten Digit Recognition",
    page_icon="✍️",
    layout="wide"
)

st.title("✍️ Handwritten Digit Recognition")
st.write(
    "Draw a digit between 0 and 9 and let our "
    "Artificial Neural Network recognize it."
)

# Load trained model
@st.cache_resource
def load_model():
    return tf.keras.models.load_model("models/mnist_ann.keras")

model = load_model()

st.success("ANN model loaded successfully!")

st.divider()

st.subheader("Draw your digit")

canvas_result = st_canvas(
    fill_color="rgba(255, 255, 255, 1)",
    stroke_width=18,
    stroke_color="#000000",
    background_color="#FFFFFF",
    height=280,
    width=280,
    drawing_mode="freedraw",
    key="digit_canvas"
)

if st.button("Predict Digit", type="primary"):

    if canvas_result.image_data is not None:

        # Convert canvas image to grayscale
        image = Image.fromarray(
            canvas_result.image_data.astype("uint8")
        ).convert("L")

        # Invert image
        image = ImageOps.invert(image)

        # Find digit boundaries
        bbox = image.getbbox()

        if bbox is None:
            st.warning("Please draw a digit first.")

        else:
            image = image.crop(bbox)

            # Resize digit
            image.thumbnail((20, 20))

            # Center digit in 28x28 image
            digit_image = Image.new("L", (28, 28), 0)

            x_offset = (28 - image.width) // 2
            y_offset = (28 - image.height) // 2

            digit_image.paste(image, (x_offset, y_offset))

            # Normalize image
            processed_image = np.array(
                digit_image, dtype="float32"
            ) / 255.0

            # Flatten image
            processed_image = processed_image.reshape(1, 784)

            # Predict digit
            prediction = model.predict(
                processed_image, verbose=0
            )

            predicted_digit = np.argmax(prediction)
            confidence = np.max(prediction) * 100

            # Display result
            st.divider()
            st.subheader("Recognition Result")

            st.metric(
                "Predicted Digit",
                str(predicted_digit)
            )

            st.write(
                f"Confidence: {confidence:.2f}%"
            )

            st.write("Prediction probabilities")

            for digit in range(10):
                st.write(f"Digit {digit}")
                st.progress(float(prediction[0][digit]))

    else:
        st.warning("Please draw a digit first.")

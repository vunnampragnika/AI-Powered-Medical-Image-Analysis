import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image
import cv2
import pandas as pd
import hashlib


# ==========================================
# PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="AI Medical Image Analysis",
    page_icon="🩺",
    layout="centered"
)


# ==========================================
# MODEL PATH
# ==========================================

MODEL_PATH = "models/chest_xray_mobilenetv2_improved.keras"


# ==========================================
# LOAD MODEL
# ==========================================

@st.cache_resource
def load_model():
    return tf.keras.models.load_model(MODEL_PATH)


model = load_model()


# ==========================================
# GET MODEL LAYERS
# ==========================================

base_model = model.get_layer(
    "mobilenetv2_1.00_224"
)

gap_layer = model.get_layer(
    "global_average_pooling2d"
)

dropout_layer = model.get_layer(
    "dropout"
)

dense_layer = model.get_layer(
    "dense"
)


# ==========================================
# SESSION STATE
# ==========================================

if "prediction_history" not in st.session_state:
    st.session_state.prediction_history = []

if "last_image_hash" not in st.session_state:
    st.session_state.last_image_hash = None


# ==========================================
# GRAD-CAM FUNCTION
# ==========================================

def generate_gradcam(image_array):

    preprocessed_image = (
        tf.keras.applications.mobilenet_v2.preprocess_input(
            image_array.copy()
        )
    )

    with tf.GradientTape() as tape:

        conv_outputs = base_model(
            preprocessed_image,
            training=False
        )

        tape.watch(conv_outputs)

        x = gap_layer(conv_outputs)

        x = dropout_layer(
            x,
            training=False
        )

        predictions = dense_layer(x)

        loss = predictions[:, 0]

    # Calculate gradients
    grads = tape.gradient(
        loss,
        conv_outputs
    )

    # Average gradients
    pooled_grads = tf.reduce_mean(
        grads,
        axis=(1, 2)
    )

    # Remove batch dimension
    conv_outputs = conv_outputs[0]
    pooled_grads = pooled_grads[0]

    # Create heatmap
    heatmap = (
        conv_outputs
        @ pooled_grads[..., tf.newaxis]
    )

    heatmap = tf.squeeze(heatmap)

    # ReLU
    heatmap = tf.maximum(
        heatmap,
        0
    )

    # Normalize
    max_value = tf.reduce_max(heatmap)

    if max_value > 0:
        heatmap /= max_value

    return heatmap.numpy()


# ==========================================
# TITLE
# ==========================================

st.title(
    "🩺 AI-Powered Medical Image Analysis Tool"
)

st.write(
    "Upload a chest X-ray image to receive "
    "an AI-assisted classification as Normal "
    "or Pneumonia."
)


# ==========================================
# PROJECT INFORMATION
# ==========================================

st.info(
    "This application is an educational/research "
    "prototype and is not intended for clinical diagnosis."
)


# ==========================================
# FILE UPLOAD
# ==========================================

uploaded_file = st.file_uploader(
    "Upload a Chest X-ray image",
    type=["jpg", "jpeg", "png"]
)


# ==========================================
# IMAGE PROCESSING
# ==========================================

if uploaded_file is not None:

    # --------------------------------------
    # Load image
    # --------------------------------------

    original_image = Image.open(
        uploaded_file
    ).convert("RGB")


    # --------------------------------------
    # Display image
    # --------------------------------------

    st.subheader(
        "Uploaded X-ray"
    )

    st.image(
        original_image,
        caption=uploaded_file.name,
        use_container_width=True
    )


    # --------------------------------------
    # Resize image
    # --------------------------------------

    resized_image = original_image.resize(
        (224, 224)
    )


    # --------------------------------------
    # Convert to NumPy
    # --------------------------------------

    image_array = np.array(
        resized_image
    ).astype("float32")


    input_image = np.expand_dims(
        image_array,
        axis=0
    )


    # ======================================
    # MODEL PREDICTION
    # ======================================

    prediction = model.predict(
        input_image,
        verbose=0
    )[0][0]


    # ======================================
    # CLASSIFICATION
    # ======================================

    if prediction >= 0.5:

        result = "PNEUMONIA"

        confidence = prediction * 100

    else:

        result = "NORMAL"

        confidence = (1 - prediction) * 100


    # ======================================
    # DISPLAY RESULT
    # ======================================

    st.subheader(
        "AI Prediction"
    )

    if result == "PNEUMONIA":

        st.warning(
            f"Prediction: {result}"
        )

    else:

        st.success(
            f"Prediction: {result}"
        )


    st.write(
        f"Confidence: **{confidence:.2f}%**"
    )

    st.progress(
        float(confidence / 100)
    )


    # ======================================
    # SAVE PREDICTION HISTORY
    # ======================================

    image_hash = hashlib.md5(
        uploaded_file.getvalue()
    ).hexdigest()


    if image_hash != st.session_state.last_image_hash:

        st.session_state.prediction_history.append(
            {
                "Image": uploaded_file.name,
                "Prediction": result,
                "Confidence": f"{confidence:.2f}%"
            }
        )

        st.session_state.last_image_hash = image_hash


    # ======================================
    # GRAD-CAM
    # ======================================

    st.subheader(
        "AI Explanation (Grad-CAM)"
    )

    heatmap = generate_gradcam(
        input_image
    )


    # Resize heatmap
    heatmap = cv2.resize(
        heatmap,
        (
            original_image.width,
            original_image.height
        )
    )


    # Convert heatmap
    heatmap_uint8 = np.uint8(
        255 * heatmap
    )


    heatmap_color = cv2.applyColorMap(
        heatmap_uint8,
        cv2.COLORMAP_JET
    )


    # Convert original image
    original_array = np.array(
        original_image
    )

    original_array = cv2.cvtColor(
        original_array,
        cv2.COLOR_RGB2BGR
    )


    # Create overlay
    overlay = cv2.addWeighted(
        original_array,
        0.6,
        heatmap_color,
        0.4,
        0
    )


    # Convert back to RGB
    overlay = cv2.cvtColor(
        overlay,
        cv2.COLOR_BGR2RGB
    )


    # Display Grad-CAM
    st.image(
        overlay,
        caption="Grad-CAM: Regions influencing the model prediction",
        use_container_width=True
    )


    st.caption(
        "Grad-CAM provides an approximate visualization "
        "of regions influencing the model prediction. "
        "It should not be interpreted as a clinical finding."
    )


# ==========================================
# PREDICTION HISTORY
# ==========================================

st.subheader(
    "📋 Prediction History"
)


if len(st.session_state.prediction_history) > 0:

    history_df = pd.DataFrame(
        st.session_state.prediction_history
    )

    history_df.index = (
        history_df.index + 1
    )

    history_df.index.name = "No."

    st.dataframe(
        history_df,
        use_container_width=True
    )


    # --------------------------------------
    # Clear history
    # --------------------------------------

    if st.button(
        "🗑️ Clear Prediction History"
    ):

        st.session_state.prediction_history = []

        st.session_state.last_image_hash = None

        st.rerun()


else:

    st.write(
        "No predictions have been made yet."
    )


# ==========================================
# FOOTER
# ==========================================

st.divider()

st.caption(
    "AI-Powered Medical Image Analysis Tool | "
    "Educational/Research Prototype"
)
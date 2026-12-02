import hashlib
import importlib
from pathlib import Path

import streamlit as st
import tensorflow as tf
import numpy as np
import pandas as pd
import cv2
from PIL import Image


# =====================================================
# PAGE CONFIGURATION
# =====================================================

st.set_page_config(
    page_title="AI-Powered Medical Image Analysis Tool",
    page_icon="🩺",
    layout="wide",
)

st.markdown(
    """
    <style>
        .block-container {
            padding-top: 1.5rem;
            padding-bottom: 2rem;
        }

        .hero {
            padding: 1.2rem;
            border-radius: 12px;
            border: 1px solid rgba(128, 128, 128, 0.35);
            margin-bottom: 1rem;
        }

        .small-note {
            font-size: 0.9rem;
            opacity: 0.8;
        }
    </style>
    """,
    unsafe_allow_html=True,
)


# =====================================================
# FILE PATHS AND MODEL
# =====================================================

BASE_DIR = Path(__file__).resolve().parent

MODEL_PATH = (
    BASE_DIR
    / "models"
    / "chest_xray_mobilenetv2_improved.keras"
)


@st.cache_resource
def load_model():
    """Load the trained chest X-ray classification model."""
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model file was not found at: {MODEL_PATH}"
        )

    return tf.keras.models.load_model(
        str(MODEL_PATH)
    )


try:
    model = load_model()
except Exception as error:
    st.error("The trained model could not be loaded.")
    st.code(str(error))
    st.info(
        "Check that the models folder contains "
        "chest_xray_mobilenetv2_improved.keras."
    )
    st.stop()


# =====================================================
# AUTHENTICATION MODULE
# =====================================================

# auth.py must be in the same project folder as app.py.
# It should provide register_user() and login_user().

try:
    auth_module = importlib.import_module("auth")
    register_user = auth_module.register_user
    login_user = auth_module.login_user
    AUTH_AVAILABLE = True
    AUTH_ERROR = ""
except Exception as error:
    AUTH_AVAILABLE = False
    AUTH_ERROR = str(error)


# =====================================================
# SESSION STATE
# =====================================================

if "logged_in" not in st.session_state:
    st.session_state.logged_in = False

if "username" not in st.session_state:
    st.session_state.username = ""

if "prediction_history" not in st.session_state:
    st.session_state.prediction_history = []

if "last_image_hash" not in st.session_state:
    st.session_state.last_image_hash = None


# =====================================================
# HELPER FUNCTIONS
# =====================================================

def prepare_image(image):
    """
    Resize the image to 224 x 224 and create a batch.

    This uses raw pixel values from 0 to 255 to match
    the original prediction code. Confirm this matches
    the preprocessing used when training your model.
    """
    resized = image.resize((224, 224))

    image_array = np.asarray(
        resized,
        dtype=np.float32,
    )

    return np.expand_dims(
        image_array,
        axis=0,
    )


def classify_image(input_image):
    """
    Predict NORMAL or PNEUMONIA.

    This assumes the model has one sigmoid output:
    values below 0.5 = NORMAL
    values at or above 0.5 = PNEUMONIA
    """
    output = model.predict(
        input_image,
        verbose=0,
    )

    score = float(np.asarray(output).reshape(-1)[0])

    # Protect the UI if the model output is invalid.
    if not np.isfinite(score):
        raise ValueError(
            "The model returned an invalid prediction."
        )

    if score < 0 or score > 1:
        raise ValueError(
            "The model output is outside the expected "
            "0-to-1 range. Check the model architecture."
        )

    if score >= 0.5:
        result = "PNEUMONIA"
        confidence = score * 100
    else:
        result = "NORMAL"
        confidence = (1 - score) * 100

    return result, confidence, score


def create_report(
    filename,
    width,
    height,
    result,
    confidence,
):
    """Create a plain-text report for the current prediction."""
    return (
        "AI-Powered Medical Image Analysis Tool\n"
        "Educational / Research Prototype\n\n"
        f"Image file: {filename}\n"
        f"Image dimensions: {width} x {height} pixels\n"
        f"Predicted class: {result}\n"
        f"Model output score: {confidence:.2f}%\n"
        "Current module: Chest X-ray classification\n\n"
        "IMPORTANT:\n"
        "This result is not a medical diagnosis. "
        "It must not replace professional medical advice "
        "or clinical assessment.\n"
    )


def make_gradcam(input_image):
    """
    Generate a Grad-CAM visualization.

    This implementation expects the model layers used
    by the existing project. If layer names differ,
    the visualization may need adjustment.
    """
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

    image_tensor = tf.convert_to_tensor(
        input_image,
        dtype=tf.float32,
    )

    with tf.GradientTape() as tape:
        feature_maps = base_model(
            image_tensor,
            training=False,
        )

        tape.watch(feature_maps)

        x = gap_layer(feature_maps)
        x = dropout_layer(x, training=False)
        predictions = dense_layer(x)

        # The model's single output represents the
        # pneumonia score for this binary classifier.
        target_score = predictions[:, 0]

    gradients = tape.gradient(
        target_score,
        feature_maps,
    )

    if gradients is None:
        raise ValueError(
            "Could not calculate Grad-CAM gradients."
        )

    weights = tf.reduce_mean(
        gradients,
        axis=(1, 2),
    )

    feature_maps = feature_maps[0]
    weights = weights[0]

    heatmap = tf.reduce_sum(
        feature_maps * weights[tf.newaxis, tf.newaxis, :],
        axis=-1,
    )

    heatmap = tf.maximum(
        heatmap,
        0,
    )

    max_value = tf.reduce_max(heatmap)

    heatmap = tf.math.divide_no_nan(
        heatmap,
        max_value,
    )

    return heatmap.numpy()


def create_gradcam_overlay(original_image, heatmap):
    """Resize the heatmap and blend it with the X-ray image."""
    heatmap = cv2.resize(
        heatmap,
        (original_image.width, original_image.height),
    )

    heatmap_uint8 = np.uint8(
        np.clip(heatmap, 0, 1) * 255
    )

    heatmap_color = cv2.applyColorMap(
        heatmap_uint8,
        cv2.COLORMAP_JET,
    )

    original_array = np.asarray(
        original_image.convert("RGB")
    )

    original_bgr = cv2.cvtColor(
        original_array,
        cv2.COLOR_RGB2BGR,
    )

    overlay = cv2.addWeighted(
        original_bgr,
        0.6,
        heatmap_color,
        0.4,
        0,
    )

    return cv2.cvtColor(
        overlay,
        cv2.COLOR_BGR2RGB,
    )


# =====================================================
# LOGIN AND REGISTRATION
# =====================================================

if not st.session_state.logged_in:

    st.title(
        "🩺 AI-Powered Medical Image Analysis Tool"
    )

    st.write(
        "Log in or create an account to access "
        "the chest X-ray analysis application."
    )

    st.info(
        "Current module: Chest X-ray classification "
        "(NORMAL / PNEUMONIA)."
    )

    if not AUTH_AVAILABLE:
        st.error(
            "The authentication module could not be loaded."
        )
        st.write(
            "Make sure auth.py is in the same folder as app.py "
            "and defines register_user() and login_user()."
        )
        st.code(AUTH_ERROR)
        st.stop()

    login_tab, register_tab = st.tabs(
        ["🔐 Login", "📝 Register"]
    )

    # ---------------- LOGIN ----------------

    with login_tab:
        st.subheader("Login")

        username = st.text_input(
            "Username",
            key="login_username",
        )

        password = st.text_input(
            "Password",
            type="password",
            key="login_password",
        )

        if st.button(
            "Login",
            use_container_width=True,
        ):
            if not username.strip() or not password:
                st.error(
                    "Please enter your username and password."
                )
            else:
                try:
                    success, returned_name = login_user(
                        username.strip(),
                        password,
                    )

                    if success:
                        st.session_state.logged_in = True
                        st.session_state.username = (
                            returned_name or username.strip()
                        )
                        st.rerun()
                    else:
                        st.error(
                            "Invalid username or password."
                        )

                except Exception as error:
                    st.error("Login failed.")
                    st.code(str(error))

    # ---------------- REGISTER ----------------

    with register_tab:
        st.subheader("Create Account")

        name = st.text_input(
            "Full Name",
            key="register_name",
        )

        new_username = st.text_input(
            "Username",
            key="register_username",
        )

        new_password = st.text_input(
            "Password",
            type="password",
            key="register_password",
        )

        confirm_password = st.text_input(
            "Confirm Password",
            type="password",
            key="confirm_password",
        )

        if st.button(
            "Register",
            use_container_width=True,
        ):
            if not all(
                [
                    name.strip(),
                    new_username.strip(),
                    new_password,
                    confirm_password,
                ]
            ):
                st.error(
                    "Please complete all registration fields."
                )

            elif new_password != confirm_password:
                st.error(
                    "The passwords do not match."
                )

            elif len(new_password) < 6:
                st.error(
                    "Use a password with at least 6 characters."
                )

            else:
                try:
                    success, message = register_user(
                        name.strip(),
                        new_username.strip(),
                        new_password,
                    )

                    if success:
                        st.success(
                            "Registration successful. You can now log in."
                        )
                    else:
                        st.error(str(message))

                except Exception as error:
                    st.error("Registration failed.")
                    st.code(str(error))


# =====================================================
# MAIN APPLICATION
# =====================================================

else:

    # ---------------- SIDEBAR ----------------

    with st.sidebar:
        st.success(
            f"Logged in as: {st.session_state.username}"
        )

        st.divider()

        if st.button(
            "🚪 Logout",
            use_container_width=True,
        ):
            st.session_state.logged_in = False
            st.session_state.username = ""
            st.session_state.prediction_history = []
            st.session_state.last_image_hash = None
            st.rerun()

    # ---------------- HEADER ----------------

    st.title(
        "🩺 AI-Powered Medical Image Analysis Tool"
    )

    st.write(
        f"Welcome, **{st.session_state.username}**!"
    )

    st.markdown(
        """
        <div class="hero">
            <h3>Medical imaging support through deep learning</h3>
            <p class="small-note">
                Upload a chest X-ray, review the model prediction,
                view a Grad-CAM visualization, and download an
                analysis report.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.subheader(
        "Current Module: Chest X-ray Analysis"
    )

    st.write(
        "The current prototype classifies chest X-ray images "
        "as NORMAL or PNEUMONIA."
    )

    st.caption(
        "Other medical-image analysis modules are future work "
        "and are not currently supported by this classifier."
    )

    st.warning(
        "Research prototype only. This application is not "
        "intended for clinical diagnosis or treatment decisions."
    )

    # ---------------- IMAGE UPLOAD ----------------

    uploaded_file = st.file_uploader(
        "Upload a chest X-ray image",
        type=["jpg", "jpeg", "png"],
    )

    if uploaded_file is not None:

        try:
            original_image = Image.open(
                uploaded_file
            ).convert("RGB")
        except Exception:
            st.error(
                "The uploaded file could not be opened. "
                "Please choose a valid JPG or PNG image."
            )
            st.stop()

        st.subheader("Uploaded X-ray")

        image_col, details_col = st.columns(
            [1.3, 1]
        )

        with image_col:
            st.image(
                original_image,
                caption=uploaded_file.name,
                use_container_width=True,
            )

        with details_col:
            st.markdown("**Image details**")
            st.write(f"**File:** {uploaded_file.name}")
            st.write(
                f"**Dimensions:** {original_image.width} "
                f"× {original_image.height} pixels"
            )
            st.write("**Accepted formats:** JPG, JPEG, PNG")
            st.caption(
                "These details do not verify that the uploaded "
                "image is a chest X-ray."
            )

        # ---------------- PREDICTION ----------------

        try:
            input_image = prepare_image(
                original_image
            )

            result, confidence, raw_score = classify_image(
                input_image
            )

        except Exception as error:
            st.error(
                "The model could not process this image."
            )
            st.code(str(error))
            st.stop()

        st.subheader("AI Prediction")

        result_col, confidence_col = st.columns(2)

        with result_col:
            if result == "PNEUMONIA":
                st.warning(
                    f"**Predicted class: {result}**"
                )
            else:
                st.success(
                    f"**Predicted class: {result}**"
                )

        with confidence_col:
            st.metric(
                "Model output score*",
                f"{confidence:.2f}%",
            )

        st.progress(
            float(np.clip(confidence / 100, 0, 1))
        )

        st.caption(
            "*This value is derived from the model output. "
            "It is not necessarily a calibrated probability "
            "and does not establish a diagnosis."
        )

        # ---------------- DOWNLOAD REPORT ----------------

        report_text = create_report(
            uploaded_file.name,
            original_image.width,
            original_image.height,
            result,
            confidence,
        )

        image_hash = hashlib.sha256(
            uploaded_file.getvalue()
        ).hexdigest()

        st.download_button(
            "⬇️ Download analysis report (.txt)",
            data=report_text,
            file_name=(
                f"analysis_report_{image_hash[:8]}.txt"
            ),
            mime="text/plain",
            use_container_width=True,
        )

        # ---------------- SAVE HISTORY ----------------

        if (
            image_hash
            != st.session_state.last_image_hash
        ):
            st.session_state.prediction_history.append(
                {
                    "User": st.session_state.username,
                    "Image": uploaded_file.name,
                    "Prediction": result,
                    "Model Output Score": f"{confidence:.2f}%",
                }
            )

            st.session_state.last_image_hash = image_hash

        # ---------------- GRAD-CAM ----------------

        st.subheader("AI Explanation (Grad-CAM)")

        try:
            heatmap = make_gradcam(
                input_image
            )

            overlay = create_gradcam_overlay(
                original_image,
                heatmap,
            )

            st.image(
                overlay,
                caption=(
                    "Grad-CAM visualization of regions "
                    "that may influence the model output"
                ),
                use_container_width=True,
            )

            st.caption(
                "Grad-CAM is an approximate model-explanation "
                "visualization, not a clinical finding."
            )

        except Exception as error:
            st.warning(
                "The prediction was generated, but the "
                "Grad-CAM visualization could not be created."
            )
            st.caption(
                "Check the model layer names and architecture."
            )
            st.code(str(error))

    # ---------------- PREDICTION HISTORY ----------------

    st.divider()
    st.subheader("📋 Prediction History")

    history = st.session_state.prediction_history

    if history:
        history_df = pd.DataFrame(history)

        st.dataframe(
            history_df,
            use_container_width=True,
        )

        csv_data = history_df.to_csv(
            index=False
        ).encode("utf-8")

        st.download_button(
            "⬇️ Download prediction history (.csv)",
            data=csv_data,
            file_name="prediction_history.csv",
            mime="text/csv",
        )

        normal_count = sum(
            item["Prediction"] == "NORMAL"
            for item in history
        )

        pneumonia_count = sum(
            item["Prediction"] == "PNEUMONIA"
            for item in history
        )

        count_col1, count_col2 = st.columns(2)

        with count_col1:
            st.metric(
                "NORMAL predictions",
                normal_count,
            )

        with count_col2:
            st.metric(
                "PNEUMONIA predictions",
                pneumonia_count,
            )

        st.caption(
            "These are counts of predictions in this session, "
            "not model accuracy or clinical performance."
        )

        if st.button(
            "🗑️ Clear Prediction History"
        ):
            st.session_state.prediction_history = []
            st.session_state.last_image_hash = None
            st.rerun()

    else:
        st.write(
            "No predictions have been made in this session."
        )

    # ---------------- FOOTER ----------------

    st.divider()

    st.caption(
        "AI-Powered Medical Image Analysis Tool | "
        "Educational / Research Prototype"
    )
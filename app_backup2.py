import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image
import cv2
import pandas as pd
import hashlib

from auth import register_user, login_user


# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="AI Medical Image Analysis",
    page_icon="🩺",
    layout="centered"
)


# --------------------------------------------------
# MODEL
# --------------------------------------------------

MODEL_PATH = "models/chest_xray_mobilenetv2_improved.keras"


@st.cache_resource
def load_model():
    return tf.keras.models.load_model(MODEL_PATH)


model = load_model()


# --------------------------------------------------
# MODEL LAYERS FOR GRAD-CAM
# --------------------------------------------------

base_model = model.get_layer("mobilenetv2_1.00_224")
gap_layer = model.get_layer("global_average_pooling2d")
dropout_layer = model.get_layer("dropout")
dense_layer = model.get_layer("dense")


# --------------------------------------------------
# SESSION STATE
# --------------------------------------------------

if "logged_in" not in st.session_state:
    st.session_state.logged_in = False

if "username" not in st.session_state:
    st.session_state.username = ""

if "prediction_history" not in st.session_state:
    st.session_state.prediction_history = []

if "last_image_hash" not in st.session_state:
    st.session_state.last_image_hash = None


# --------------------------------------------------
# LOGIN / REGISTER PAGE
# --------------------------------------------------

if not st.session_state.logged_in:

    st.title("🩺 AI-Powered Medical Image Analysis Tool")

    st.write(
        "Login or create an account to access the "
        "AI-powered medical image analysis platform."
    )

    st.info(
        "Current module: Chest X-ray Analysis — "
        "Normal / Pneumonia classification."
    )

    login_tab, register_tab = st.tabs(
        ["🔐 Login", "📝 Register"]
    )


    # --------------------------------------------------
    # LOGIN
    # --------------------------------------------------

    with login_tab:

        st.subheader("Login")

        username = st.text_input(
            "Username",
            key="login_username"
        )

        password = st.text_input(
            "Password",
            type="password",
            key="login_password"
        )

        if st.button(
            "Login",
            use_container_width=True
        ):

            if username == "" or password == "":
                st.error(
                    "Please enter both username and password."
                )

            else:
                success, name = login_user(
                    username,
                    password
                )

                if success:

                    st.session_state.logged_in = True
                    st.session_state.username = name

                    st.success(
                        f"Welcome, {name}!"
                    )

                    st.rerun()

                else:

                    st.error(
                        "Invalid username or password."
                    )


    # --------------------------------------------------
    # REGISTER
    # --------------------------------------------------

    with register_tab:

        st.subheader("Create Account")

        name = st.text_input(
            "Full Name",
            key="register_name"
        )

        new_username = st.text_input(
            "Username",
            key="register_username"
        )

        new_password = st.text_input(
            "Password",
            type="password",
            key="register_password"
        )

        confirm_password = st.text_input(
            "Confirm Password",
            type="password",
            key="confirm_password"
        )

        if st.button(
            "Register",
            use_container_width=True
        ):

            if (
                name == ""
                or new_username == ""
                or new_password == ""
                or confirm_password == ""
            ):

                st.error(
                    "Please fill in all fields."
                )

            elif new_password != confirm_password:

                st.error(
                    "Passwords do not match."
                )

            elif len(new_password) < 6:

                st.error(
                    "Password must contain at least 6 characters."
                )

            else:

                success, message = register_user(
                    name,
                    new_username,
                    new_password
                )

                if success:

                    st.success(
                        "Registration successful! "
                        "You can now login."
                    )

                else:

                    st.error(message)


# --------------------------------------------------
# MAIN APPLICATION
# --------------------------------------------------

else:

    # --------------------------------------------------
    # SIDEBAR
    # --------------------------------------------------

    with st.sidebar:

        st.success(
            f"Logged in as: {st.session_state.username}"
        )

        st.divider()

        if st.button(
            "🚪 Logout",
            use_container_width=True
        ):

            st.session_state.logged_in = False
            st.session_state.username = ""
            st.session_state.prediction_history = []
            st.session_state.last_image_hash = None

            st.rerun()


    # --------------------------------------------------
    # MAIN TITLE
    # --------------------------------------------------

    st.title(
        "🩺 AI-Powered Medical Image Analysis Tool"
    )

    st.write(
        f"Welcome, **{st.session_state.username}**!"
    )

    st.write(
        "An AI-assisted platform for medical image "
        "analysis using deep learning and explainable AI."
    )


    # --------------------------------------------------
    # CURRENT MODULE
    # --------------------------------------------------

    st.subheader("Current Module: Chest X-ray Analysis")

    st.write(
        "Upload a chest X-ray image to receive an "
        "AI-assisted classification as Normal or Pneumonia."
    )

    st.caption(
        "The current prototype supports chest X-ray "
        "classification. Additional medical image analysis "
        "modules can be integrated in future versions."
    )


    # --------------------------------------------------
    # DISCLAIMER
    # --------------------------------------------------

    st.info(
        "This application is an educational/research "
        "prototype and is not intended for clinical diagnosis."
    )


    # --------------------------------------------------
    # IMAGE UPLOAD
    # --------------------------------------------------

    uploaded_file = st.file_uploader(
        "Upload a Chest X-ray image",
        type=["jpg", "jpeg", "png"]
    )


    if uploaded_file is not None:

        # --------------------------------------------------
        # DISPLAY ORIGINAL IMAGE
        # --------------------------------------------------

        original_image = Image.open(
            uploaded_file
        ).convert("RGB")

        st.subheader("Uploaded X-ray")

        st.image(
            original_image,
            caption=uploaded_file.name,
            use_container_width=True
        )


        # --------------------------------------------------
        # PREPROCESS IMAGE
        # --------------------------------------------------

        resized_image = original_image.resize(
            (224, 224)
        )

        image_array = np.array(
            resized_image
        ).astype("float32")

        input_image = np.expand_dims(
            image_array,
            axis=0
        )


        # --------------------------------------------------
        # MODEL PREDICTION
        # --------------------------------------------------

        prediction = model.predict(
            input_image,
            verbose=0
        )[0][0]


        if prediction >= 0.5:

            result = "PNEUMONIA"
            confidence = prediction * 100

        else:

            result = "NORMAL"
            confidence = (1 - prediction) * 100


        # --------------------------------------------------
        # DISPLAY RESULT
        # --------------------------------------------------

        st.subheader("AI Prediction")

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


        # --------------------------------------------------
        # PREDICTION HISTORY
        # --------------------------------------------------

        image_hash = hashlib.md5(
            uploaded_file.getvalue()
        ).hexdigest()


        if image_hash != st.session_state.last_image_hash:

            st.session_state.prediction_history.append(
                {
                    "User": st.session_state.username,
                    "Image": uploaded_file.name,
                    "Prediction": result,
                    "Confidence": f"{confidence:.2f}%"
                }
            )

            st.session_state.last_image_hash = image_hash


        # --------------------------------------------------
        # GRAD-CAM
        # --------------------------------------------------

        st.subheader(
            "AI Explanation (Grad-CAM)"
        )


        preprocessed_image = (
            tf.keras.applications.mobilenet_v2
            .preprocess_input(
                input_image.copy()
            )
        )


        with tf.GradientTape() as tape:

            conv_outputs = base_model(
                preprocessed_image,
                training=False
            )

            tape.watch(conv_outputs)

            x = gap_layer(
                conv_outputs
            )

            x = dropout_layer(
                x,
                training=False
            )

            predictions = dense_layer(x)

            loss = predictions[:, 0]


        grads = tape.gradient(
            loss,
            conv_outputs
        )

        pooled_grads = tf.reduce_mean(
            grads,
            axis=(1, 2)
        )

        conv_outputs = conv_outputs[0]

        pooled_grads = pooled_grads[0]


        heatmap = (
            conv_outputs
            @ pooled_grads[..., tf.newaxis]
        )

        heatmap = tf.squeeze(
            heatmap
        )

        heatmap = tf.maximum(
            heatmap,
            0
        )


        max_value = tf.reduce_max(
            heatmap
        )


        if max_value > 0:

            heatmap /= max_value


        heatmap = heatmap.numpy()


        # --------------------------------------------------
        # CREATE GRAD-CAM OVERLAY
        # --------------------------------------------------

        heatmap = cv2.resize(
            heatmap,
            (
                original_image.width,
                original_image.height
            )
        )


        heatmap_uint8 = np.uint8(
            255 * heatmap
        )


        heatmap_color = cv2.applyColorMap(
            heatmap_uint8,
            cv2.COLORMAP_JET
        )


        original_array = np.array(
            original_image
        )


        original_array = cv2.cvtColor(
            original_array,
            cv2.COLOR_RGB2BGR
        )


        overlay = cv2.addWeighted(
            original_array,
            0.6,
            heatmap_color,
            0.4,
            0
        )


        overlay = cv2.cvtColor(
            overlay,
            cv2.COLOR_BGR2RGB
        )


        st.image(
            overlay,
            caption=(
                "Grad-CAM: Regions influencing "
                "the model prediction"
            ),
            use_container_width=True
        )


        st.caption(
            "Grad-CAM provides an approximate "
            "visualization of regions influencing "
            "the model prediction. It should not "
            "be interpreted as a clinical finding."
        )


    # --------------------------------------------------
    # PREDICTION HISTORY
    # --------------------------------------------------

    st.subheader(
        "📋 Prediction History"
    )


    if len(
        st.session_state.prediction_history
    ) > 0:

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


    # --------------------------------------------------
    # FOOTER
    # --------------------------------------------------

    st.divider()

    st.caption(
        "AI-Powered Medical Image Analysis Tool | "
        "Educational/Research Prototype"
    )
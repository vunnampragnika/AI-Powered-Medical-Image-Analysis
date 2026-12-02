import tensorflow as tf
import numpy as np
import matplotlib.pyplot as plt
import cv2
from PIL import Image

# -----------------------------------
# Paths
# -----------------------------------

model_path = "../models/chest_xray_mobilenetv2_improved.keras"

# -----------------------------------
# Load model
# -----------------------------------

model = tf.keras.models.load_model(model_path)

print("Improved model loaded successfully!")

# Get important layers
base_model = model.get_layer("mobilenetv2_1.00_224")
gap_layer = model.get_layer("global_average_pooling2d")
dropout_layer = model.get_layer("dropout")
dense_layer = model.get_layer("dense")

# -----------------------------------
# Select X-ray
# -----------------------------------

image_path = input("\nEnter the path of the X-ray image: ")

original_image = Image.open(image_path).convert("RGB")

# Resize
image = original_image.resize((224, 224))

image_array = np.array(image).astype("float32")

# Add batch dimension
input_image = np.expand_dims(image_array, axis=0)

# -----------------------------------
# Normal prediction
# -----------------------------------

prediction = model.predict(
    input_image,
    verbose=0
)[0][0]

if prediction >= 0.5:
    predicted_class = "PNEUMONIA"
    confidence = prediction * 100
else:
    predicted_class = "NORMAL"
    confidence = (1 - prediction) * 100

print("\nPrediction:", predicted_class)
print(f"Confidence: {confidence:.2f}%")

# -----------------------------------
# Grad-CAM
# -----------------------------------

# Convert input for MobileNetV2
preprocessed_image = tf.keras.applications.mobilenet_v2.preprocess_input(
    input_image
)

with tf.GradientTape() as tape:

    # Get MobileNetV2 feature maps
    conv_outputs = base_model(
        preprocessed_image,
        training=False
    )

    # Watch feature maps
    tape.watch(conv_outputs)

    # Continue through classification layers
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

# Average gradients across spatial dimensions
pooled_grads = tf.reduce_mean(
    grads,
    axis=(1, 2)
)

# Remove batch dimension
conv_outputs = conv_outputs[0]
pooled_grads = pooled_grads[0]

# Weight feature maps
heatmap = conv_outputs @ pooled_grads[..., tf.newaxis]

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

heatmap = heatmap.numpy()

# -----------------------------------
# Resize heatmap
# -----------------------------------

heatmap = cv2.resize(
    heatmap,
    (original_image.width, original_image.height)
)

# Convert to 0-255
heatmap_uint8 = np.uint8(
    255 * heatmap
)

# Create colored heatmap
heatmap_color = cv2.applyColorMap(
    heatmap_uint8,
    cv2.COLORMAP_JET
)

# Original image
original_array = np.array(
    original_image
)

original_array = cv2.cvtColor(
    original_array,
    cv2.COLOR_RGB2BGR
)

# Overlay
overlay = cv2.addWeighted(
    original_array,
    0.6,
    heatmap_color,
    0.4,
    0
)

# Convert RGB
overlay = cv2.cvtColor(
    overlay,
    cv2.COLOR_BGR2RGB
)

# -----------------------------------
# Display
# -----------------------------------

plt.figure(figsize=(12, 5))

plt.subplot(1, 2, 1)

plt.imshow(
    original_image,
    cmap="gray"
)

plt.title("Original X-ray")
plt.axis("off")

plt.subplot(1, 2, 2)

plt.imshow(overlay)

plt.title(
    f"Grad-CAM: {predicted_class} ({confidence:.2f}%)"
)

plt.axis("off")

plt.tight_layout()

# Save
plt.savefig(
    "../models/gradcam_result.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()

print("\nGrad-CAM result saved successfully!")
print("Saved to: models/gradcam_result.png")
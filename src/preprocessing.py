import tensorflow as tf

# ==============================
# IMAGE SETTINGS
# ==============================

IMAGE_SIZE = (224, 224)


# ==============================
# DATA AUGMENTATION
# ==============================

data_augmentation = tf.keras.Sequential([
    tf.keras.layers.RandomFlip("horizontal"),
    tf.keras.layers.RandomRotation(0.05),
    tf.keras.layers.RandomZoom(0.1)
])


# ==============================
# NORMALIZATION
# ==============================

normalization = tf.keras.layers.Rescaling(
    1.0 / 255
)


# ==============================
# TEST
# ==============================

print("Image preprocessing components created successfully.")
print("Image size:", IMAGE_SIZE)
print("Normalization: Pixel values converted from 0-255 to 0-1")
print("Data augmentation: Flip, Rotation, Zoom")
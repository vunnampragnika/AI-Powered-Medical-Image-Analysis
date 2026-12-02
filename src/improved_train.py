import tensorflow as tf
import os
import numpy as np
import matplotlib.pyplot as plt

# ==========================================
# SETTINGS
# ==========================================

dataset_path = "../dataset/Chest X-Ray Images/chest_xray"

IMAGE_SIZE = (224, 224)
BATCH_SIZE = 32
SEED = 42
EPOCHS = 10

# ==========================================
# LOAD DATA
# ==========================================

train_dataset = tf.keras.utils.image_dataset_from_directory(
    dataset_path + "/train",
    validation_split=0.20,
    subset="training",
    seed=SEED,
    image_size=IMAGE_SIZE,
    batch_size=BATCH_SIZE,
    label_mode="binary"
)

validation_dataset = tf.keras.utils.image_dataset_from_directory(
    dataset_path + "/train",
    validation_split=0.20,
    subset="validation",
    seed=SEED,
    image_size=IMAGE_SIZE,
    batch_size=BATCH_SIZE,
    label_mode="binary"
)

print("\nClasses:")
print(train_dataset.class_names)

# ==========================================
# DATA AUGMENTATION
# ==========================================

data_augmentation = tf.keras.Sequential([
    tf.keras.layers.RandomFlip("horizontal"),
    tf.keras.layers.RandomRotation(0.05),
    tf.keras.layers.RandomZoom(0.1)
])

# ==========================================
# MOBILE NET V2
# ==========================================

base_model = tf.keras.applications.MobileNetV2(
    input_shape=(224, 224, 3),
    include_top=False,
    weights="imagenet"
)

base_model.trainable = False

# ==========================================
# BUILD MODEL
# ==========================================

inputs = tf.keras.Input(shape=(224, 224, 3))

x = data_augmentation(inputs)

x = tf.keras.applications.mobilenet_v2.preprocess_input(x)

x = base_model(x, training=False)

x = tf.keras.layers.GlobalAveragePooling2D()(x)

x = tf.keras.layers.Dropout(0.4)(x)

outputs = tf.keras.layers.Dense(
    1,
    activation="sigmoid"
)(x)

model = tf.keras.Model(inputs, outputs)

# ==========================================
# COMPILE
# ==========================================

model.compile(
    optimizer=tf.keras.optimizers.Adam(
        learning_rate=0.0001
    ),
    loss="binary_crossentropy",
    metrics=[
        "accuracy",
        tf.keras.metrics.Precision(name="precision"),
        tf.keras.metrics.Recall(name="recall")
    ]
)

model.summary()

# ==========================================
# CLASS WEIGHTS
# ==========================================

# Class 0 = NORMAL
# Class 1 = PNEUMONIA

normal_count = 1341
pneumonia_count = 3875

total = normal_count + pneumonia_count

class_weight = {
    0: total / (2 * normal_count),
    1: total / (2 * pneumonia_count)
}

print("\nClass weights:")
print(class_weight)

# ==========================================
# TRAIN
# ==========================================

history = model.fit(
    train_dataset,
    validation_data=validation_dataset,
    epochs=EPOCHS,
    class_weight=class_weight
)

# ==========================================
# SAVE MODEL
# ==========================================

os.makedirs("../models", exist_ok=True)

model.save(
    "../models/chest_xray_mobilenetv2_improved.keras"
)

np.save(
    "../models/improved_training_history.npy",
    history.history
)

print("\n================================")
print("Improved training completed!")
print("================================")

print(
    "Model saved to: "
    "models/chest_xray_mobilenetv2_improved.keras"
)

print(
    "History saved to: "
    "models/improved_training_history.npy"
)

# ==========================================
# PLOT ACCURACY
# ==========================================

plt.figure(figsize=(8, 5))

plt.plot(
    history.history["accuracy"],
    label="Training Accuracy"
)

plt.plot(
    history.history["val_accuracy"],
    label="Validation Accuracy"
)

plt.xlabel("Epoch")
plt.ylabel("Accuracy")

plt.title(
    "Improved Model Training and Validation Accuracy"
)

plt.legend()

plt.tight_layout()

plt.show()
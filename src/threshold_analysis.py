import tensorflow as tf
import numpy as np
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

dataset_path = "../dataset/Chest X-Ray Images/chest_xray"
model_path = "../models/chest_xray_mobilenetv2.keras"

IMAGE_SIZE = (224, 224)
BATCH_SIZE = 32
SEED = 42

# Load validation dataset
validation_dataset = tf.keras.utils.image_dataset_from_directory(
    dataset_path + "/train",
    validation_split=0.20,
    subset="validation",
    seed=SEED,
    image_size=IMAGE_SIZE,
    batch_size=BATCH_SIZE,
    label_mode="binary",
    shuffle=False
)

# Load trained model
model = tf.keras.models.load_model(model_path)

print("\nModel loaded successfully!")

# Get probabilities
y_true = []
y_prob = []

for images, labels in validation_dataset:

    predictions = model.predict(images, verbose=0).flatten()

    y_true.extend(labels.numpy().astype(int))
    y_prob.extend(predictions)

y_true = np.array(y_true)
y_prob = np.array(y_prob)

# Test different thresholds
thresholds = [0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70]

print("\n========== THRESHOLD ANALYSIS ==========")

for threshold in thresholds:

    y_pred = (y_prob >= threshold).astype(int)

    accuracy = accuracy_score(y_true, y_pred)
    precision = precision_score(y_true, y_pred, zero_division=0)
    recall = recall_score(y_true, y_pred, zero_division=0)
    f1 = f1_score(y_true, y_pred, zero_division=0)

    print(
        f"Threshold: {threshold:.2f} | "
        f"Accuracy: {accuracy:.4f} | "
        f"Precision: {precision:.4f} | "
        f"Recall: {recall:.4f} | "
        f"F1: {f1:.4f}"
    )

print("\nThreshold analysis completed!")
import tensorflow as tf
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay

dataset_path = "../dataset/Chest X-Ray Images/chest_xray"
model_path = "../models/chest_xray_mobilenetv2.keras"

IMAGE_SIZE = (224, 224)
BATCH_SIZE = 32

# Load test dataset
test_dataset = tf.keras.utils.image_dataset_from_directory(
    dataset_path + "/test",
    image_size=IMAGE_SIZE,
    batch_size=BATCH_SIZE,
    label_mode="binary",
    shuffle=False
)

# Load model
model = tf.keras.models.load_model(model_path)

# Get predictions
y_true = []
y_pred = []

for images, labels in test_dataset:

    predictions = model.predict(images, verbose=0)

    predictions = (predictions >= 0.5).astype(int).flatten()

    y_true.extend(labels.numpy().astype(int))
    y_pred.extend(predictions)

# Confusion matrix
cm = confusion_matrix(y_true, y_pred)

print("Confusion Matrix:")
print(cm)

# Display confusion matrix
disp = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=["NORMAL", "PNEUMONIA"]
)

disp.plot()

plt.title("Chest X-ray Classification Confusion Matrix")
plt.tight_layout()

# Save figure
plt.savefig("../models/confusion_matrix.png", dpi=300)

plt.show()

print("\nConfusion matrix saved successfully!")
print("Saved to: models/confusion_matrix.png")
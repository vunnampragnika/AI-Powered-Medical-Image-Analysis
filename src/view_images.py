import os
import matplotlib.pyplot as plt
from PIL import Image

dataset_path = "../dataset/Chest X-Ray Images/chest_xray"

normal_path = os.path.join(dataset_path, "train", "NORMAL")
pneumonia_path = os.path.join(dataset_path, "train", "PNEUMONIA")

normal_images = os.listdir(normal_path)
pneumonia_images = os.listdir(pneumonia_path)

normal_image = normal_images[0]
pneumonia_image = pneumonia_images[0]

normal = Image.open(
    os.path.join(normal_path, normal_image)
)

pneumonia = Image.open(
    os.path.join(pneumonia_path, pneumonia_image)
)

plt.figure(figsize=(10, 5))

plt.subplot(1, 2, 1)
plt.imshow(normal, cmap="gray")
plt.title("Normal Chest X-ray")
plt.axis("off")

plt.subplot(1, 2, 2)
plt.imshow(pneumonia, cmap="gray")
plt.title("Pneumonia Chest X-ray")
plt.axis("off")

plt.tight_layout()
plt.show()
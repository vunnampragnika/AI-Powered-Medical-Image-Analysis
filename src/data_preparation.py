import tensorflow as tf

# ==============================
# DATASET LOCATION
# ==============================

dataset_path = "../dataset/Chest X-Ray Images/chest_xray"


# ==============================
# IMAGE SETTINGS
# ==============================

IMAGE_SIZE = (224, 224)
BATCH_SIZE = 32
SEED = 42


# ==============================
# LOAD TRAINING DATA
# ==============================
# 80% of the original training
# images will be used for training.

train_dataset = tf.keras.utils.image_dataset_from_directory(
    dataset_path + "/train",
    validation_split=0.20,
    subset="training",
    seed=SEED,
    image_size=IMAGE_SIZE,
    batch_size=BATCH_SIZE,
    label_mode="binary"
)


# ==============================
# LOAD VALIDATION DATA
# ==============================
# 20% of the original training
# images will be used for validation.

validation_dataset = tf.keras.utils.image_dataset_from_directory(
    dataset_path + "/train",
    validation_split=0.20,
    subset="validation",
    seed=SEED,
    image_size=IMAGE_SIZE,
    batch_size=BATCH_SIZE,
    label_mode="binary"
)


# ==============================
# LOAD TEST DATA
# ==============================
# The test dataset is kept
# completely separate.

test_dataset = tf.keras.utils.image_dataset_from_directory(
    dataset_path + "/test",
    image_size=IMAGE_SIZE,
    batch_size=BATCH_SIZE,
    label_mode="binary",
    shuffle=False
)


# ==============================
# DISPLAY INFORMATION
# ==============================

print("\nClass names:")
print(train_dataset.class_names)

print("\nData preparation completed successfully!")
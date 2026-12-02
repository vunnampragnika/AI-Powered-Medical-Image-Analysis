import tensorflow as tf

model_path = "../models/chest_xray_mobilenetv2_improved.keras"

model = tf.keras.models.load_model(model_path)

print("\nModel layers:\n")

for layer in model.layers:
    print(layer.name, "->", layer.output_shape if hasattr(layer, "output_shape") else "")
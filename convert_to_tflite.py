import tensorflow as tf

print("Converting 5-class crowd estimation model...")

# Load trained model
model = tf.keras.models.load_model("models/csi_crowd_cnn.h5")
model.summary()

# Convert to TFLite
converter = tf.lite.TFLiteConverter.from_keras_model(model)
converter.target_spec.supported_ops = [
    tf.lite.OpsSet.TFLITE_BUILTINS,
]

tflite_model = converter.convert()

# Save
with open("models/csi_crowd_cnn.tflite", "wb") as f:
    f.write(tflite_model)

print("✅ Crowd estimation model converted!")
print(f"Model size: {len(tflite_model)/1024:.1f} KB")
print("Classes:")
print("  0 → Empty Room")
print("  1 → 1 Person")
print("  2 → 2 People")
print("  3 → Small Group (3-5)")
print("  4 → Crowd (6+)")
import tensorflow as tf

interpreter = tf.lite.Interpreter(model_path="models/csi_motion_cnn.tflite")
interpreter.allocate_tensors()

input_details = interpreter.get_input_details()

print("Model input details:")
print(input_details)

import numpy as np
import tensorflow as tf
from datetime import datetime
import firebase_admin
from firebase_admin import credentials, db
from PIL import Image

# =================================================
# FIREBASE SETUP
# =================================================
cred = credentials.Certificate("firebase/firebase_key.json")

firebase_admin.initialize_app(cred, {
    "databaseURL": "https://through-wall-human-detection-default-rtdb.firebaseio.com/"
})

ref = db.reference("motion_logs")

# =================================================
# LOAD TFLITE MODEL
# =================================================
interpreter = tf.lite.Interpreter(
    model_path="models/csi_motion_cnn.tflite"
)
interpreter.allocate_tensors()

input_details = interpreter.get_input_details()
output_details = interpreter.get_output_details()

print("Model expects shape:", input_details[0]['shape'])

# =================================================
# LOAD AND PREPROCESS IMAGE (RGB)
# =================================================
img_path = "data/cnn_input/motion/motion_0.png"

img = Image.open(img_path).convert("RGB")  # force RGB
img = img.resize((64, 64))

img = np.array(img, dtype=np.float32) / 255.0

# reshape to (1, 64, 64, 3)
img = np.expand_dims(img, axis=0)

print("Input image shape:", img.shape)

# =================================================
# RUN INFERENCE
# =================================================
interpreter.set_tensor(input_details[0]['index'], img)
interpreter.invoke()

prediction = interpreter.get_tensor(output_details[0]['index'])[0][0]

# =================================================
# DECISION LOGIC
# =================================================
if prediction > 0.5:
    status = "Motion Detected"
else:
    status = "No Motion"

# =================================================
# SEND RESULT TO FIREBASE
# =================================================
current_time = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

csi_signal = img[0, 32, :, 0].tolist()  # 64 values from middle row

data = {
    "status": status,
    "confidence": float(prediction),
    "time": current_time,
    "csi_values": [round(float(v), 4) for v in csi_signal]
}

ref.push(data)

print("Prediction confidence:", prediction)
print("Status:", status)
print("✅ Result sent to Firebase successfully")

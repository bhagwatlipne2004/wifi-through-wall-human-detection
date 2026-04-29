import firebase_admin
from firebase_admin import credentials, db
import datetime

cred = credentials.Certificate("firebase/firebase_key.json")

firebase_admin.initialize_app(cred, {
    'databaseURL': "https://through-wall-human-detection-default-rtdb.firebaseio.com/"
})

ref = db.reference("motion_logs")

ref.push({
    "status": "Motion Detected",
    "confidence": 0.91,
    "time": datetime.datetime.now().strftime("%H:%M:%S")
})

print("Test data sent!")

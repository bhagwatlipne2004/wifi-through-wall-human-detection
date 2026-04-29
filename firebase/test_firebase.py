import firebase_admin
from firebase_admin import credentials, db
from datetime import datetime

cred = credentials.Certificate("firebase/firebase_key.json")

firebase_admin.initialize_app(cred, {
    "databaseURL": "https://through-wall-human-detection-default-rtdb.firebaseio.com/"
})

ref = db.reference("motion_logs")

data = {
    "status": "Motion Detected",
    "time": datetime.now().strftime("%Y-%m-%d %H:%M:%S")
}

ref.push(data)

print("✅ Data sent to Firebase successfully")

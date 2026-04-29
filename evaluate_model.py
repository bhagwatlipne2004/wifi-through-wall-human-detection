import numpy as np
import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from sklearn.metrics import classification_report, confusion_matrix

# Load model
model = tf.keras.models.load_model("models/csi_crowd_cnn.h5")

# Data generator - MUST specify same class order as training!
datagen = ImageDataGenerator(rescale=1./255)
test_gen = datagen.flow_from_directory(
    "data/cnn_input",
    target_size=(64, 64),
    batch_size=32,
    class_mode="categorical",
    classes=[
        'no_motion',
        'one_person',
        'two_people',
        'small_group',
        'crowd',
    ],
    shuffle=False
)

print("Class indices:", test_gen.class_indices)

# Predict
predictions = model.predict(test_gen)
predicted_labels = np.argmax(predictions, axis=1)
true_labels = test_gen.classes

# Class names
class_names = [
    "Empty Room",
    "1 Person",
    "2 People",
    "Small Group (3-5)",
    "Crowd (6+)"
]

print("\nConfusion Matrix:")
print(confusion_matrix(true_labels, predicted_labels))

print("\nClassification Report:")
print(classification_report(
    true_labels,
    predicted_labels,
    target_names=class_names,
    labels=list(range(5))
))

# Per class accuracy
print("\nClass Test Results:")
print("-" * 50)
cm = confusion_matrix(true_labels, predicted_labels)
for i, name in enumerate(class_names):
    correct = cm[i][i]
    total = cm[i].sum()
    pct = (correct/total)*100 if total > 0 else 0
    predicted_class = class_names[np.argmax(cm[i])]
    status = "✅" if pct >= 80 else "❌"
    print(f"{status} Expected: {name:<20} Got: {predicted_class:<20} {pct:.1f}%")
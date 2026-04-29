import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout
from tensorflow.keras.preprocessing.image import ImageDataGenerator
import matplotlib.pyplot as plt

# Settings
IMG_SIZE   = 64
BATCH_SIZE = 8
DATASET_PATH = "data/cnn_input"
NUM_CLASSES  = 5

# Data generators
datagen = ImageDataGenerator(
    rescale=1./255,
    validation_split=0.2,
    rotation_range=10,
    width_shift_range=0.1,
    height_shift_range=0.1,
    horizontal_flip=False,
)

train_data = datagen.flow_from_directory(
    DATASET_PATH,
    target_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH_SIZE,
    class_mode='categorical',        # ← changed from binary
    classes=[                        # ← fixed class order
        'no_motion',
        'one_person',
        'two_people',
        'small_group',
        'crowd',
    ],
    subset='training'
)

val_data = datagen.flow_from_directory(
    DATASET_PATH,
    target_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH_SIZE,
    class_mode='categorical',        # ← changed from binary
    classes=[                        # ← fixed class order
        'no_motion',
        'one_person',
        'two_people',
        'small_group',
        'crowd',
    ],
    subset='validation'
)

print("Class indices:", train_data.class_indices)

# ── CNN Model ─────────────────────────────────────
model = Sequential([
    # Block 1
    Conv2D(32, (3,3), activation='relu',
           input_shape=(IMG_SIZE, IMG_SIZE, 3)),
    MaxPooling2D(2, 2),

    # Block 2
    Conv2D(64, (3,3), activation='relu'),
    MaxPooling2D(2, 2),

    # Block 3
    Conv2D(128, (3,3), activation='relu'),
    MaxPooling2D(2, 2),

    # Classifier
    Flatten(),
    Dense(256, activation='relu'),
    Dropout(0.5),
    Dense(128, activation='relu'),
    Dropout(0.3),

    # Output — 5 classes
    Dense(NUM_CLASSES, activation='softmax'),  # ← changed
])

model.compile(
    optimizer='adam',
    loss='categorical_crossentropy',           # ← changed
    metrics=['accuracy']
)

model.summary()

# ── Train ─────────────────────────────────────────
history = model.fit(
    train_data,
    validation_data=val_data,
    epochs=20,                                 # ← more epochs
    callbacks=[
        tf.keras.callbacks.EarlyStopping(
            monitor='val_accuracy',
            patience=5,
            restore_best_weights=True
        )
    ]
)

# ── Save ──────────────────────────────────────────
model.save("models/csi_crowd_cnn.h5")
print("✅ 5-class CNN training completed!")
print(f"Final training accuracy  : {history.history['accuracy'][-1]*100:.1f}%")
print(f"Final validation accuracy: {history.history['val_accuracy'][-1]*100:.1f}%")

# ── Plot Training History ─────────────────────────
plt.figure(figsize=(12, 4))

plt.subplot(1, 2, 1)
plt.plot(history.history['accuracy'], label='Train')
plt.plot(history.history['val_accuracy'], label='Validation')
plt.title('Model Accuracy')
plt.xlabel('Epoch')
plt.ylabel('Accuracy')
plt.legend()

plt.subplot(1, 2, 2)
plt.plot(history.history['loss'], label='Train')
plt.plot(history.history['val_loss'], label='Validation')
plt.title('Model Loss')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.legend()

plt.tight_layout()
plt.savefig('models/training_history.png')
print("✅ Training history plot saved!")
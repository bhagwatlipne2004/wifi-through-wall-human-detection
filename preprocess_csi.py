import numpy as np
import os
from scipy.signal import butter, filtfilt

# ── Helper Functions ──────────────────────────────
def normalize(signal):
    return (signal - np.mean(signal)) / (np.std(signal) + 1e-8)

def bandpass_filter(signal, lowcut=0.1, highcut=5.0, fs=50):
    nyq  = 0.5 * fs
    low  = lowcut / nyq
    high = highcut / nyq
    b, a = butter(3, [low, high], btype='band')
    return filtfilt(b, a, signal)

def static_removal(signal, window=20):
    static  = np.convolve(
        signal, np.ones(window)/window, mode='same')
    dynamic = signal - static
    return dynamic

# ── 5 Classes ─────────────────────────────────────
classes = [
    "no_motion",
    "one_person",
    "two_people",
    "small_group",
    "crowd",
]

for cls in classes:
    input_path  = f"data/simulated_/{cls}"
    output_path = f"data/processed/{cls}"
    os.makedirs(output_path, exist_ok=True)

    count = 0
    for file in os.listdir(input_path):
        if file.endswith(".npy"):
            csi = np.load(os.path.join(input_path, file))
            csi = normalize(csi)
            csi = bandpass_filter(csi)
            csi = static_removal(csi)
            np.save(os.path.join(output_path, file), csi)
            count += 1

    print(f"✅ Preprocessed {count} samples: {cls}")

print("✅ All 5-class CSI data preprocessed!")
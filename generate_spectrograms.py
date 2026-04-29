import numpy as np
import os
import matplotlib.pyplot as plt
from scipy.signal import spectrogram

# ── 5 Classes ─────────────────────────────────────
classes = [
    "no_motion",
    "one_person",
    "two_people",
    "small_group",
    "crowd",
]

for cls in classes:
    input_path  = f"data/processed/{cls}"
    output_path = f"data/cnn_input/{cls}"
    os.makedirs(output_path, exist_ok=True)

    count = 0
    for file in os.listdir(input_path):
        if file.endswith(".npy"):
            signal = np.load(os.path.join(input_path, file))

            f, t, Sxx = spectrogram(signal, fs=50)

            plt.figure(figsize=(3, 3))
            plt.pcolormesh(t, f, Sxx, shading='gouraud')
            plt.axis('off')

            filename = file.replace(".npy", ".png")
            plt.savefig(
                os.path.join(output_path, filename),
                bbox_inches='tight', pad_inches=0)
            plt.close()
            count += 1

    print(f"✅ Generated {count} spectrograms: {cls}")

print("✅ All 5-class spectrograms generated!")
print("   Ready for CNN training.")
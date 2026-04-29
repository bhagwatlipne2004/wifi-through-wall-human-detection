import numpy as np
import os

samples = 800  # more samples for better training
length  = 500
time    = np.linspace(0, 10, length)

paths = {
    "no_motion":   "data/simulated_/no_motion",
    "one_person":  "data/simulated_/one_person",
    "two_people":  "data/simulated_/two_people",
    "small_group": "data/simulated_/small_group",
    "crowd":       "data/simulated_/crowd",
}

for path in paths.values():
    os.makedirs(path, exist_ok=True)

# Class 0: Empty Room — completely flat, no periodic signals
for i in range(samples):
    # Only tiny random noise, no sine waves at all
    csi = np.random.normal(0, 0.003, length)
    # Add very slow environmental drift
    drift = 0.01 * np.sin(2 * np.pi * 0.05 * time + np.random.uniform(0, 2*np.pi))
    csi += drift
    np.save(f"{paths['no_motion']}/no_motion_{i}.npy", csi)

# Class 1: 1 Person — single strong distinct breathing
for i in range(samples):
    breath_freq = np.random.uniform(0.22, 0.28)  # narrow, distinct range
    breathing = 0.25 * np.sin(2 * np.pi * breath_freq * time + np.random.uniform(0, 2*np.pi))
    # Heartbeat component — unique to 1 person
    heartbeat = 0.08 * np.sin(2 * np.pi * 1.1 * time + np.random.uniform(0, 2*np.pi))
    # Very rare walking
    walking = 0.10 * np.sin(2 * np.pi * 0.8 * time) * \
              np.random.choice([0,1], length, p=[0.85, 0.15])
    noise = np.random.normal(0, 0.004, length)
    csi = breathing + heartbeat + walking + noise
    np.save(f"{paths['one_person']}/one_person_{i}.npy", csi)

# Class 2: 2 People — two clearly different breathing patterns
for i in range(samples):
    # Person 1
    bf1 = np.random.uniform(0.20, 0.27)
    b1  = 0.20 * np.sin(2 * np.pi * bf1 * time + np.random.uniform(0, 2*np.pi))
    w1  = 0.15 * np.sin(2 * np.pi * 1.1 * time) * \
          np.random.choice([0,1], length, p=[0.7, 0.3])
    # Person 2 — different frequency and phase
    bf2 = np.random.uniform(0.32, 0.42)
    b2  = 0.20 * np.sin(2 * np.pi * bf2 * time + np.random.uniform(0, 2*np.pi))
    w2  = 0.15 * np.sin(2 * np.pi * 1.8 * time) * \
          np.random.choice([0,1], length, p=[0.7, 0.3])
    noise = np.random.normal(0, 0.007, length)
    csi = b1 + w1 + b2 + w2 + noise
    np.save(f"{paths['two_people']}/two_people_{i}.npy", csi)

# Class 3: Small Group (3-5) — multiple overlapping breathing patterns
for i in range(samples):
    n   = np.random.randint(3, 6)
    csi = np.zeros(length)
    # Spread breathing freqs evenly across 0.2-0.5 Hz range
    b_freqs = np.linspace(0.20, 0.50, n)
    w_freqs = np.linspace(0.8,  2.5,  n)
    for p in range(n):
        phase = np.random.uniform(0, 2*np.pi)
        b = 0.18 * np.sin(2*np.pi*b_freqs[p]*time + phase)
        w = 0.14 * np.sin(2*np.pi*w_freqs[p]*time + np.random.uniform(0, 2*np.pi)) * \
            np.random.choice([0,1], length, p=[0.5, 0.5])
        csi += b + w
    csi += np.random.normal(0, 0.012, length)
    np.save(f"{paths['small_group']}/small_group_{i}.npy", csi)

# Class 4: Crowd (6+) — dense overlapping signals, high complexity
for i in range(samples):
    n   = np.random.randint(8, 15)
    csi = np.zeros(length)
    for p in range(n):
        freq_b = np.random.uniform(0.20, 0.60)
        freq_w = np.random.uniform(1.0,  4.0)
        phase  = np.random.uniform(0, 2*np.pi)
        b = 0.16 * np.sin(2*np.pi*freq_b*time + phase)
        w = 0.13 * np.sin(2*np.pi*freq_w*time + np.random.uniform(0, 2*np.pi)) * \
            np.random.choice([0,1], length, p=[0.2, 0.8])
        csi += b + w
    csi += np.random.normal(0, 0.025, length)
    np.save(f"{paths['crowd']}/crowd_{i}.npy", csi)

print("✅ Improved 5-class CSI dataset generated!")
print(f"Total: {samples*5} samples ({samples} per class)")
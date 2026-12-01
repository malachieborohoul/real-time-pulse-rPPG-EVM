import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import butter, filtfilt

data = np.loadtxt("channels.csv", delimiter=",", skiprows=1)
data = data[data[:, 0] > 5]
t = data[:, 0]
green = data[:, 2]
fs = (len(t) - 1) / (t[-1] - t[0])

signal = green - green.mean()

def moving_average(x, seconds):
    n = max(1, int(round(seconds * fs)))          # how many frames fit in that many seconds
    return np.convolve(x, np.ones(n) / n, mode="same")

fast_part = moving_average(signal, 0.25)          # averaging over 0.25 s smooths away the quick jitter
slow_part = moving_average(signal, 1.4)           # averaging over 1.4 s keeps only the slow drift
by_hand = fast_part - slow_part                   # smooth, minus the slow drift

b, a = butter(3, [0.7, 4.0], btype="band", fs=fs)
scipy_filtered = filtfilt(b, a, signal)

fig, axes = plt.subplots(2, 1, sharex=True, figsize=(10, 6))
axes[0].plot(t, signal, label="signal")
axes[0].plot(t, slow_part, label="slow part (1.4 s average)")
axes[0].legend()
axes[0].set_title("the signal and its slow part")
axes[1].plot(t, by_hand, label="by hand: quick average minus slow average")
axes[1].plot(t, scipy_filtered, label="scipy band-pass filter", linestyle="--")
axes[1].legend()
axes[1].set_title("two ways to remove the slow part and the jitter")
axes[1].set_xlabel("time (s)")
plt.tight_layout()
plt.show()
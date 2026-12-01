import numpy as np
from scipy.signal import butter, filtfilt

import matplotlib.pyplot as plt

data= np.loadtxt("channels.csv",delimiter=",",skiprows=1)

t = data[:,0]

fs = (len(t)-1) / (t[-1]-t[0])

print(f"{len(t)} frames, {fs:.1f} fps")

names =["blue","green","red"]

colors = ["tab:blue","tab:green","tab:red"]

b,a=butter(3,[0.7,4.0],btype="band",fs=fs)

fig, axes=plt.subplots(3,1,sharex=True, figsize=(10,7))

for i in range(3):
    raw = data[:, 1 + i]
    filtered = filtfilt(b, a, raw - raw.mean())

    spectrum = np.abs(np.fft.rfft(filtered)) ** 2
    freqs = np.fft.rfftfreq(len(filtered), d=1 / fs)
    in_band = (freqs >= 0.7) & (freqs <= 4.0)
    peak = freqs[in_band][np.argmax(spectrum[in_band])]
    near_peak = in_band & (np.abs(freqs - peak) <= 0.15)
    share = spectrum[near_peak].sum() / spectrum[in_band].sum()

    axes[i].plot(t, filtered, color=colors[i])
    axes[i].set_title(f"{names[i]}: strongest rhythm {peak * 60:.0f} bpm, "
                      f"{share:.0%} of the energy sits there")
    print(f"{names[i]:>5}: strongest rhythm {peak * 60:.0f} bpm, share {share:.0%}")

axes[2].set_xlabel("time (s)")
plt.tight_layout()
plt.savefig("channels.png", dpi=120)
plt.show()
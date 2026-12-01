import numpy as np

import matplotlib.pyplot as plt

from scipy.signal import butter, filtfilt,find_peaks

data=np.loadtxt("channels.csv",delimiter = ",",skiprows=1)

data = data[(data[:,0] > 5) &( data[:,0] < 20)]

t = data[:,0]

green = data[:,2]

fs = (len(t)-1)/(t[-1]-t[0])

print(f"{len(t)} frames / {fs:.1f} fps")

signal = green - green.mean()
b,a=butter(3,[0.7,4.0], btype="band",fs=fs)

filtered = filtfilt(b,a,signal)
min_gap=max(1,int(fs*60/150))

peaks,_=find_peaks(filtered,distance=min_gap,prominence=0.3*filtered.std())

beats_time=t[peaks]
gaps = np.diff(beats_time)

bpm = 60/np.median(gaps)

print(f"{len(peaks)} beats found, typical gap {np.median(gaps):.2f} s -> {bpm:.0f} bpm")


plt.plot(t,filtered)

plt.plot(t[peaks],filtered[peaks],"ro")

plt.title(f"{len(peaks)} beats found, about {bpm:.0f} bpm")

plt.xlabel("time (s)")

plt.show()
import numpy as np
import matplotlib.pyplot as plt

from scipy.signal import butter,filtfilt

data = np.loadtxt("channels.csv",delimiter = ",",skiprows=1)

data = data[data[:,0]>5]

t=data[:,0]

green = data[:,2]

fs = (len(t))/(t[-1]-t[0])

print(f"{len(t)} frames / {fs} fps")
signal = green - green.mean()

b,a=butter(3,[0.7,4.0], btype="band", fs=fs)
filtered=filtfilt(b,a,signal)

fig, axes = plt.subplots(2,1,sharex=True, figsize = (10,6))
axes[0].plot(t,signal)
axes[0].set_title("before the filter")

axes[1].plot(t,filtered)

axes[1].set_title("after filter (0.7 to 4 Hz only)")

axes[1].set_xlabel("time s")

plt.tight_layout()

plt.show()






import numpy as np

from collections import deque

from scipy.signal import butter, filtfilt, find_peaks

def estimate_bpm(times,greens):
    t = np.array(times)
    green = np.array(greens)

    duration = t[-1] - t[0]

    if duration < 5:
        return None

    fs = len(t)/duration
    signal = green - green.mean()

    b,a=butter(3,[0.7,4.0],btype="band",fs=fs)

    filtered=filtfilt(b,a,signal)

    min_gap = max(1,int(fs*60+150))

    peaks,_=find_peaks(filtered,distance=min_gap,prominence=0.3*filtered.std())

    if len(peaks) < 3:
        return None

    gaps = np.diff(t[peaks])

    return 60/np.median(gaps)



rng=np.random.default_rng(1)

times = deque(i/15 for i in range(150))

greens = deque(35 + 0.4 * np.sin(2 * np.pi * 1.2 * t) + rng.normal(0, 0.15) for t in times)



print("bpm:", estimate_bpm(times, greens))

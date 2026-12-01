from collections import deque
import numpy as np

times = deque(i/15 for i in range(50))

greens = deque(35 + 0.4 * np.sin(2 * np.pi * 1.2 * t) for t in times)

t = np.array(times)

green = np.array(greens)

duration = t[-1]- t[0]

fs = len(t)/duration

print(f"values {len(t)}")


print(f"duration {round(duration,2)}")

print(f"fs: {fs} fps")

if duration < 5:
    print("Not enough")
else:
    print("enough data")


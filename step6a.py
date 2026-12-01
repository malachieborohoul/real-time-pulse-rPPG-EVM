import numpy as np
import matplotlib.pyplot as plt
# data = np.loadtxt("channels.csv",delimiter=",",skiprows=1)

# print(data.shape)

# print(data[:3])

# t=data[:,0]

# green = data[:,2]

# fs = (len(t)-1) / (t[-1]-t[0])


# print(f"{len(t)} frames in {t[-1]:.1f} s -> {fs:.1f} frames per second")

t = [0, 1, 2, 3, 4]
y = [40, 42, 41, 39, 40]

plt.plot(t,y)
plt.show()
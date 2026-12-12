from sklearn.datasets import fetch_openml
import matplotlib.pyplot as plt
import numpy as np
from preprocessing import normalise

mnist = fetch_openml("mnist_784", version=1, as_frame=False, data_home="data")

X = mnist.data
X = normalise(X)

print("Data type:", X.dtype)
print("Pixel range:", X.min(), X.max())
print("Memory (MB):", X.nbytes / 1e6)

y = mnist.target.astype(int)

print("Images:", X.shape)
print("Labels:", y.shape)

plt.imshow(X[0].reshape(28, 28), cmap="gray")
plt.title(f"Label: {y[0]}")
print("Data type:", X.dtype)
print("Pixel range:", X.min(), X.max())
print("Classes:", np.unique(y))
print("Class distribution:", np.bincount(y))
plt.show()
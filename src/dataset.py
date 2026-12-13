from sklearn.datasets import fetch_openml
import matplotlib.pyplot as plt
import numpy as np
from preprocessing import normalise, split_dataset

# Load the MNIST dataset from OpenML
#mnist = fetch_openml("mnist_784", version=1, as_frame=False, data_home="data")

#X = mnist.data
#y = mnist.target.astype(int)

# Normalise the pixel values to the range [0, 1]
#X = normalise(X)
#print("Data type:", X.dtype)
#print("Pixel range:", X.min(), X.max())
#print("Memory (MB):", X.nbytes / 1e6)

# Split the dataset into training, validation, and testing sets
#X_train, X_val, X_test, y_train, y_val, y_test = split_dataset(X, y)
#print("Training:", X_train.shape)
#print("Validation:", X_val.shape)
#print("Testing:", X_test.shape)

# Visualise a sample image from the dataset
#print("Labels:", y.shape)
#print("Images:", X.shape)

#plt.imshow(X[0].reshape(28, 28), cmap="gray")
#plt.title(f"Label: {y[0]}")
#print("Data type:", X.dtype)
#print("Pixel range:", X.min(), X.max())
#print("Classes:", np.unique(y))
#print("Class distribution:", np.bincount(y))
#plt.show()

def load_dataset():
    mnist = fetch_openml("mnist_784", version=1, as_frame=False, data_home="data")
    X = mnist.data
    y = mnist.target.astype(int)

    return X, y
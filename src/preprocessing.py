import numpy as np
from sklearn.model_selection import train_test_split

# Normalise the pixel values to the range [0, 1]
def normalise(X):
    return X.astype(np.float32) / 255.0

# Split the dataset into training, validation, and testing sets
def split_dataset(X, y):
    X_train, X_test = X[:60000], X[60000:]
    y_train, y_test = y[:60000], y[60000:]

    X_train, X_val, y_train, y_val = train_test_split(X_train, y_train, test_size=10000, random_state=42, stratify=y_train)

    return X_train, X_val, X_test, y_train, y_val, y_test
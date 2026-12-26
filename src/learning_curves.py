import numpy as np
import matplotlib.pyplot as plt
from dataset import load_dataset
from preprocessing import normalise, split_dataset
from model import create_model

def plot_learning_curves():
    X, y = load_dataset()
    X = normalise(X)

    X_train, X_val, _, y_train, y_val, _ = split_dataset(X, y)
    model = create_model()
    train_accuracy = []
    val_accuracy = []
    epochs = 30

    for epoch in range(epochs):
        model.partial_fit(X_train, y_train, classes=np.arange(10))
        train_accuracy.append(model.score(X_train, y_train))
        val_accuracy.append(model.score(X_val, y_val))

    plt.plot(range(1, epochs + 1), train_accuracy, label="Training")
    plt.plot(range(1, epochs + 1), val_accuracy, label="Validation")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.title("MLP Learning Curves")
    plt.legend()
    plt.grid(True)
    #plt.savefig("results/mlp_learning_curves.png", dpi=200, bbox_inches="tight")
    plt.show()

if __name__ == "__main__":
    plot_learning_curves()
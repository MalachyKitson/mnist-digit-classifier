import joblib
import matplotlib.pyplot as plt
from sklearn.metrics import ConfusionMatrixDisplay, classification_report
import numpy as np

from dataset import load_dataset
from preprocessing import normalise, split_dataset


def evaluate():
    X, y = load_dataset()
    X = normalise(X)

    _, X_val, _, _, y_val, _ = split_dataset(X, y)

    model = joblib.load("models/mlp_classifier.joblib")

    y_pred = model.predict(X_val)
    print(classification_report(y_val, y_pred, digits=4))

    ConfusionMatrixDisplay.from_predictions(y_val, y_pred, cmap="Blues")

    plt.title("MLP Validation Confusion Matrix")
    #plt.savefig("results/mlp_confusion_matrix.png", dpi=200, bbox_inches="tight")
    plt.show()

    incorrect = np.where(y_pred != y_val)[0]
    fig, axes = plt.subplots(3, 5, figsize=(10, 6))
    for ax, i in zip(axes.flat, incorrect[:15]):
        ax.imshow(X_val[i].reshape(28, 28), cmap="gray")
        ax.set_title(f"True: {y_val[i]} | Pred: {y_pred[i]}")
        ax.axis("off")

    plt.tight_layout()
    #plt.savefig("results/mlp_misclassifications.png", dpi=200, bbox_inches="tight")
    plt.show()


if __name__ == "__main__":
    evaluate()
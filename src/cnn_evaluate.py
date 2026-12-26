import torch
import matplotlib.pyplot as plt
from torch.utils.data import DataLoader
from sklearn.metrics import classification_report, ConfusionMatrixDisplay
from dataset import load_dataset
from preprocessing import normalise, split_dataset
from cnn_dataset import to_tensor_dataset
from cnn_model import DigitCNN


def evaluate():
    X, y = load_dataset()
    X = normalise(X)

    _, X_val, _, _, y_val, _ = split_dataset(X, y)

    val_dataset = to_tensor_dataset(X_val, y_val)
    val_loader = DataLoader(val_dataset, batch_size=128, shuffle=False)

    model = DigitCNN()
    model.load_state_dict(torch.load("models/cnn_classifier.pth", map_location="cpu", weights_only=True))
    model.eval()
    predictions = []
    with torch.no_grad():
        for images, labels in val_loader:
            outputs = model(images)
            predictions.extend(outputs.argmax(dim=1).tolist())
            
    print(classification_report(y_val, predictions, digits=4))

    ConfusionMatrixDisplay.from_predictions(y_val, predictions, cmap="Blues")
    plt.title("CNN Validation Confusion Matrix")
    #plt.savefig("results/cnn_confusion_matrix.png", dpi=200, bbox_inches="tight")
    plt.show()


if __name__ == "__main__":
    evaluate()
import joblib
import torch
from torch.utils.data import DataLoader
from sklearn.metrics import accuracy_score, f1_score
from dataset import load_dataset
from preprocessing import normalise, split_dataset
from cnn_dataset import to_tensor_dataset
from cnn_model import DigitCNN


def compare():
    X, y = load_dataset()
    X = normalise(X)

    _, _, X_test, _, _, y_test = split_dataset(X, y)

    # MLP inference
    mlp = joblib.load("models/mlp_classifier.joblib")
    mlp_predictions = mlp.predict(X_test)

    # CNN inference
    cnn = DigitCNN()
    cnn.load_state_dict(torch.load("models/cnn_classifier.pth", map_location="cpu", weights_only=True))
    cnn.eval()

    loader = DataLoader(to_tensor_dataset(X_test, y_test), batch_size=128, shuffle=False)

    cnn_predictions = []

    with torch.no_grad():
        for images, labels in loader:
            cnn_predictions.extend(cnn(images).argmax(dim=1).tolist())

    for name, predictions in [("MLP", mlp_predictions),("CNN", cnn_predictions)]:
        print(f"{name} accuracy: {accuracy_score(y_test, predictions):.2%}")
        print(f"{name} macro F1: {f1_score(y_test, predictions, average='macro'):.4f}")


if __name__ == "__main__":
    compare()
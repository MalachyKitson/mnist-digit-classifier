import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from dataset import load_dataset
from preprocessing import normalise, split_dataset
from cnn_dataset import to_tensor_dataset
from cnn_model import DigitCNN
from pathlib import Path

def train():
    torch.manual_seed(42)
    X, y = load_dataset()
    X = normalise(X)
    X_train, X_val, _, y_train, y_val, _ = split_dataset(X, y)

    train_dataset = to_tensor_dataset(X_train, y_train)
    train_loader = DataLoader(train_dataset, batch_size=128, shuffle=True)
    model = DigitCNN()
    criterion = nn.CrossEntropyLoss()
    optimiser = torch.optim.Adam(model.parameters(), lr=0.001)
    
    val_dataset = to_tensor_dataset(X_val, y_val)
    val_loader = DataLoader(val_dataset, batch_size=128, shuffle=False)

    Path("models").mkdir(exist_ok=True)
    best_accuracy = 0.0

    epochs = 5
    for epoch in range(epochs):
        model.train()
        total_loss = 0.0

        for images, labels in train_loader:
            optimiser.zero_grad()

            outputs = model(images)
            loss = criterion(outputs, labels)

            loss.backward()
            optimiser.step()

            total_loss += loss.item() * images.size(0)

        print(f"Epoch {epoch + 1}/{epochs} | " f"Loss: {total_loss / len(train_dataset):.4f}")

        model.eval()
        correct = 0
        with torch.no_grad():
            for images, labels in val_loader:
                outputs = model(images)
                predictions = outputs.argmax(dim=1)
                correct += (predictions == labels).sum().item()

        accuracy = correct / len(val_dataset)
        print(f"Validation accuracy: {accuracy:.4%}")

        if accuracy > best_accuracy:
            best_accuracy = accuracy

            torch.save(model.state_dict(), "models/cnn_classifier.pth")
            print("Best model saved.")

if __name__ == "__main__":
    train()
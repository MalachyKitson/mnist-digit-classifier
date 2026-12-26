import torch
import torch.nn as nn

class DigitCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(nn.Conv2d(1, 32, kernel_size=3, padding=1), nn.ReLU(), nn.MaxPool2d(2), nn.Conv2d(32, 64, kernel_size=3, padding=1), nn.ReLU(), nn.MaxPool2d(2))
        self.classifier = nn.Sequential(nn.Flatten(), nn.Linear(64 * 7 * 7, 128), nn.ReLU(), nn.Linear(128, 10))

    def forward(self, X):
        X = self.features(X)
        X = self.classifier(X)
        return X

if __name__ == "__main__":
    model = DigitCNN()
    X = torch.rand(128, 1, 28, 28)

    print(model)
    print("Output shape:", model(X).shape)
    print("Parameters:", sum(p.numel() for p in model.parameters()))
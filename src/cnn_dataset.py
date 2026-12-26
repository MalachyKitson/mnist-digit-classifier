import torch
from torch.utils.data import TensorDataset
from dataset import load_dataset
from preprocessing import normalise, split_dataset
from torch.utils.data import DataLoader


def to_tensor_dataset(X, y):
    X = torch.from_numpy(X).reshape(-1, 1, 28, 28)
    y = torch.tensor(y, dtype=torch.long)
    return TensorDataset(X, y)


if __name__ == "__main__":
    X, y = load_dataset()
    X = normalise(X)
    X_train, _, _, y_train, _, _ = split_dataset(X, y)
    dataset = to_tensor_dataset(X_train, y_train)

    loader = DataLoader(dataset, batch_size=128, shuffle=True)
    images, labels = next(iter(loader))

    print("Number of batches:", len(loader))
    print("Image batch shape:", images.shape)
    print("Label batch shape:", labels.shape)

    print("Dataset size:", len(dataset))
    print("Image shape:", dataset[0][0].shape)
    print("Label:", dataset[0][1])
from dataset import load_dataset
from preprocessing import normalise, split_dataset
from model import create_model


def tune():
    X, y = load_dataset()
    X = normalise(X)

    X_train, X_val, _, y_train, y_val, _ = split_dataset(X, y)

    for alpha in [0.0001, 0.001, 0.01, 0.1, 1.0]:
        model = create_model()
        model.set_params(alpha=alpha, verbose=False)
        model.fit(X_train, y_train)
        print(f"Alpha: {alpha:.4f} | " f"Train: {model.score(X_train, y_train):.4f} | " f"Val: {model.score(X_val, y_val):.4f}")

if __name__ == "__main__":
    tune()
from dataset import load_dataset
from preprocessing import normalise, split_dataset
from model import create_model
import joblib
from pathlib import Path

def train():
    X, y = load_dataset()
    X = normalise(X)

    X_train, X_val, X_test, y_train, y_val, y_test = split_dataset(X, y)

    model = create_model()
    model.fit(X_train, y_train)

    print("Training accuracy:", model.score(X_train, y_train))
    print("Validation accuracy:", model.score(X_val, y_val))

    Path("models").mkdir(exist_ok=True)

    joblib.dump(model, "models/mlp_classifier.joblib")
    print("Model saved successfully.")

if __name__ == "__main__":
    train()
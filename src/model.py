from sklearn.neural_network import MLPClassifier

def create_model():
    return MLPClassifier(hidden_layer_sizes=(128, 64), activation="relu", solver="adam", learning_rate_init=0.001, batch_size=128, max_iter=30, random_state=42, verbose=True)
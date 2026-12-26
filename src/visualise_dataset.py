import matplotlib.pyplot as plt
from dataset import load_dataset


def visualise():
    X, y = load_dataset()

    fig, axes = plt.subplots(4, 10, figsize=(10, 4))

    for i, ax in enumerate(axes.flat):
        ax.imshow(X[i].reshape(28, 28), cmap="gray")
        ax.axis("off")
        ax.set_title(str(y[i]))

    plt.tight_layout()
    plt.savefig("results/mnist_samples.png", dpi=200)
    plt.show()


if __name__ == "__main__":
    visualise()
# MNIST Digit Classifier

A comparative machine learning and computer vision project investigating the performance of fully connected and convolutional neural networks for handwritten digit recognition.

## Dataset

The MNIST dataset contains 70,000 labelled 28×28 grayscale images.

![MNIST dataset samples](results/mnist_samples.png)

Pixel intensities are normalised to [0, 1], with data partitioned into 50,000 training, 10,000 validation and 10,000 test samples to support model selection and independent evaluation.

## Methodology

- **Multilayer Perceptron (MLP):** Established a fully connected baseline using a 784 → 128 → 64 → 10 architecture.
- **Optimisation:** Investigated overfitting through learning curves, L2 regularisation, hyperparameter grid search and early stopping.
- **Convolutional Neural Network (CNN):** Implemented convolutional layers, max pooling and a custom PyTorch training loop to exploit spatial image features.
- **Evaluation:** Compared both architectures using accuracy, precision, recall, macro F1-score and confusion matrices.

## Results

| Metric                |     MLP |        CNN |
| --------------------- | ------: | ---------: |
| Validation accuracy   |  98.13% |     98.54% |
| Test accuracy         |  98.03% | **98.78%** |
| Test macro F1-score   |  0.9802 | **0.9877** |
| Classification errors |     197 |    **122** |
| Trainable parameters  | 109,386 |    421,642 |
| Training epochs       |      30 |          5 |

The CNN achieved a **38.07% reduction in test classification errors** relative to the optimised MLP, demonstrating improved generalisation in this experiment.

![CNN confusion matrix](results/cnn_confusion_matrix.png)

## Technologies

Python · PyTorch · Scikit-learn · NumPy · Pandas · Matplotlib · Joblib

## Running the Project

Install dependencies:

```bash
python -m pip install -r requirements.txt
```

Train and compare both models:

```bash
python src/train.py
python src/cnn_train.py
python src/compare.py
```

MNIST is downloaded automatically. Trained models are generated locally, and reported results may vary slightly across hardware and software environments.

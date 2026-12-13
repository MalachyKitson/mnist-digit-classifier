# MNIST Digit Classifier

A machine learning and computer vision project for handwritten digit recognition using neural networks trained on the MNIST dataset.

## Dataset

The MNIST database consists of 70,000 labelled grayscale images of handwritten digits (0–9), each with a resolution of 28×28 pixels.

The dataset is partitioned into 50,000 training, 10,000 validation and 10,000 testing samples.

## Model Architecture

The current implementation uses a Multilayer Perceptron (MLP) with:

- Architecture: 784 → 128 → 64 → 10
- Activation: ReLU
- Optimiser: Adam
- Input normalisation: [0, 1]
"""
Practice: Introduction to Deep Learning
This starter lab is dependency-light so it runs even before heavy DL libraries are installed.
Extend it with PyTorch or TensorFlow as you progress through the course.
"""

import math
import random


def sigmoid(x: float) -> float:
    return 1 / (1 + math.exp(-x))


def tiny_neuron(inputs, weights, bias):
    activation = sum(x * w for x, w in zip(inputs, weights)) + bias
    return sigmoid(activation)


def main():
    random.seed(42)
    inputs = [0.8, 0.4, 0.2]
    weights = [0.5, -0.3, 0.9]
    bias = 0.1
    prediction = tiny_neuron(inputs, weights, bias)
    print("Topic: Introduction to Deep Learning")
    print(f"Tiny neuron prediction: {prediction:.4f}")
    print("Next step: replace this toy neuron with a real tensor implementation.")


if __name__ == "__main__":
    main()

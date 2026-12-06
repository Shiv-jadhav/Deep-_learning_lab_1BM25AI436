
---
language:
- en
license: mit
tags:
- image-classification
- cifar10
- convolutional-neural-network
- pytorch
---

# CIFAR-10 CNN Classifier

## Model Description

A basic Convolutional Neural Network trained to classify
images from the CIFAR-10 dataset.

## Dataset

CIFAR-10 contains 60,000 colour images belonging to
10 different classes.

## Architecture

- Convolution layer: 3 to 32 channels
- Max pooling
- Convolution layer: 32 to 64 channels
- Max pooling
- Fully connected layer
- Output layer: 10 classes

## Training Configuration

- Optimizer: Adam
- Learning rate: 0.001
- Batch size: 64
- Epochs: 50
- Loss: Cross Entropy

## Evaluation

Test accuracy: 62.05%

## Limitations

This is an educational model trained using a subset
of CIFAR-10. Its accuracy should not be considered
representative of state-of-the-art CIFAR-10 models.

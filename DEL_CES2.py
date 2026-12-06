
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import matplotlib.pyplot as plt

from torch.utils.data import Dataset, DataLoader, Subset
from datasets import load_dataset
from huggingface_hub import HfApi


# ============================================================
# 1. CONFIGURATION
# ============================================================

SEED = 42
BATCH_SIZE = 64
EPOCHS = 50
TRAIN_LIMIT = 10000
TEST_LIMIT = 2000

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

torch.manual_seed(SEED)
np.random.seed(SEED)

if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

OUTPUT_DIR = Path("lab2_results")
OUTPUT_DIR.mkdir(exist_ok=True)

print("Using device:", DEVICE)


# ============================================================
# 2. HUGGING FACE HUB INTRODUCTION
# ============================================================

def explore_huggingface():
    print("\n===== HUGGING FACE HUB =====")

    api = HfApi()

    print("Searching for CIFAR-10 datasets...")

    datasets_found = api.list_datasets(
        search="cifar10",
        limit=5
    )

    for dataset in datasets_found:
        print("Dataset:", dataset.id)

    print("\nLoading CIFAR-10 dataset...")

    dataset = load_dataset("uoft-cs/cifar10")

    print("\nDataset information:")
    print(dataset)

    print("\nTraining features:")
    print(dataset["train"].features)

    return dataset


# ============================================================
# 3. NUMPY CONVOLUTION IMPLEMENTATION
# ============================================================

def convolution2d(
    image,
    kernel,
    stride=1,
    padding=0
):
    """
    Basic 2D convolution using NumPy.

    image: 2D input matrix
    kernel: 2D filter
    stride: movement of kernel
    padding: number of zero-padding pixels
    """

    image = np.pad(
        image,
        ((padding, padding), (padding, padding)),
        mode="constant"
    )

    kernel_height, kernel_width = kernel.shape
    image_height, image_width = image.shape

    output_height = (
        (image_height - kernel_height) // stride
    ) + 1

    output_width = (
        (image_width - kernel_width) // stride
    ) + 1

    output = np.zeros(
        (output_height, output_width)
    )

    for i in range(output_height):
        for j in range(output_width):

            region = image[
                i * stride:i * stride + kernel_height,
                j * stride:j * stride + kernel_width
            ]

            output[i, j] = np.sum(region * kernel)

    return output


# ============================================================
# 4. NUMPY MAX POOLING IMPLEMENTATION
# ============================================================

def max_pooling2d(
    image,
    pool_size=2,
    stride=2
):
    """
    Max pooling using NumPy.
    """

    height, width = image.shape

    output_height = (
        (height - pool_size) // stride
    ) + 1

    output_width = (
        (width - pool_size) // stride
    ) + 1

    output = np.zeros(
        (output_height, output_width)
    )

    for i in range(output_height):
        for j in range(output_width):

            region = image[
                i * stride:i * stride + pool_size,
                j * stride:j * stride + pool_size
            ]

            output[i, j] = np.max(region)

    return output


# ============================================================
# 5. EXPLORE KERNEL SIZE, STRIDE AND PADDING
# ============================================================

def demonstrate_operations():

    print("\n===== NUMPY CONVOLUTION =====")

    image = np.array([
        [1, 2, 3, 4, 5],
        [6, 7, 8, 9, 10],
        [11, 12, 13, 14, 15],
        [16, 17, 18, 19, 20],
        [21, 22, 23, 24, 25]
    ])

    kernel = np.array([
        [1, 0, -1],
        [1, 0, -1],
        [1, 0, -1]
    ])

    print("Input image:\n", image)
    print("Kernel:\n", kernel)

    result1 = convolution2d(
        image, kernel,
        stride=1,
        padding=0
    )

    print("\nKernel size 3x3, stride 1, padding 0:")
    print(result1)

    result2 = convolution2d(
        image, kernel,
        stride=2,
        padding=0
    )

    print("\nKernel size 3x3, stride 2, padding 0:")
    print(result2)

    result3 = convolution2d(
        image, kernel,
        stride=1,
        padding=1
    )

    print("\nKernel size 3x3, stride 1, padding 1:")
    print(result3)

    print("\n===== NUMPY MAX POOLING =====")

    pooling_result = max_pooling2d(
        image,
        pool_size=2,
        stride=2
    )

    print("Max pooling result:")
    print(pooling_result)


# ============================================================
# 6. CIFAR-10 DATASET
# ============================================================

class CIFAR10Dataset(Dataset):

    def __init__(self, hf_dataset):

        self.dataset = hf_dataset

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, index):

        sample = self.dataset[index]

        image = np.array(
            sample["img"].convert("RGB"),
            dtype=np.float32
        )

        image = image / 255.0

        image = torch.from_numpy(
            image.transpose(2, 0, 1).copy()
        )

        label = torch.tensor(
            sample["label"],
            dtype=torch.long
        )

        return image, label


# ============================================================
# 7. CNN MODEL
# ============================================================

class CIFAR10CNN(nn.Module):

    def __init__(self):

        super().__init__()

        self.features = nn.Sequential(

            # First convolution block
            nn.Conv2d(
                3, 32,
                kernel_size=3,
                stride=1,
                padding=1
            ),

            nn.ReLU(),

            nn.MaxPool2d(
                kernel_size=2,
                stride=2
            ),

            # Second convolution block
            nn.Conv2d(
                32, 64,
                kernel_size=3,
                stride=1,
                padding=1
            ),

            nn.ReLU(),

            nn.MaxPool2d(
                kernel_size=2,
                stride=2
            )
        )

        self.classifier = nn.Sequential(

            nn.Flatten(),

            nn.Linear(64 * 8 * 8, 128),

            nn.ReLU(),

            nn.Dropout(0.3),

            nn.Linear(128, 10)
        )

    def forward(self, x):

        x = self.features(x)

        x = self.classifier(x)

        return x


# ============================================================
# 8. TRAINING FUNCTION
# ============================================================

def train_model(
    model,
    train_loader,
    test_loader
):

    criterion = nn.CrossEntropyLoss()

    optimizer = optim.Adam(
        model.parameters(),
        lr=0.001
    )

    history = {
        "train_loss": [],
        "test_accuracy": []
    }

    for epoch in range(EPOCHS):

        model.train()

        running_loss = 0.0

        for images, labels in train_loader:

            images = images.to(DEVICE)
            labels = labels.to(DEVICE)

            optimizer.zero_grad()

            outputs = model(images)

            loss = criterion(
                outputs,
                labels
            )

            loss.backward()

            optimizer.step()

            running_loss += (
                loss.item() * images.size(0)
            )

        epoch_loss = (
            running_loss / len(train_loader.dataset)
        )

        test_accuracy = evaluate_model(
            model,
            test_loader
        )

        history["train_loss"].append(epoch_loss)

        history["test_accuracy"].append(
            test_accuracy
        )

        print(
            f"Epoch {epoch + 1}/{EPOCHS} | "
            f"Loss: {epoch_loss:.4f} | "
            f"Test Accuracy: {test_accuracy:.2f}%"
        )

    return history


# ============================================================
# 9. MODEL EVALUATION
# ============================================================

def evaluate_model(model, test_loader):

    model.eval()

    correct = 0
    total = 0

    with torch.no_grad():

        for images, labels in test_loader:

            images = images.to(DEVICE)
            labels = labels.to(DEVICE)

            outputs = model(images)

            predictions = torch.argmax(
                outputs,
                dim=1
            )

            total += labels.size(0)

            correct += (
                predictions == labels
            ).sum().item()

    accuracy = 100 * correct / total

    return accuracy


# ============================================================
# 10. MODEL CARD GENERATION
# ============================================================

def create_model_card(accuracy):

    model_card = f"""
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
- Batch size: {BATCH_SIZE}
- Epochs: {EPOCHS}
- Loss: Cross Entropy

## Evaluation

Test accuracy: {accuracy:.2f}%

## Limitations

This is an educational model trained using a subset
of CIFAR-10. Its accuracy should not be considered
representative of state-of-the-art CIFAR-10 models.
"""

    with open(
        OUTPUT_DIR / "MODEL_CARD.md",
        "w",
        encoding="utf-8"
    ) as file:

        file.write(model_card)

    print("\nModel card generated.")


# ============================================================
# 11. VISUALIZATION
# ============================================================

def plot_results(history):

    plt.figure(figsize=(10, 4))

    plt.subplot(1, 2, 1)

    plt.plot(
        history["train_loss"],
        marker="o"
    )

    plt.title("Training Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")

    plt.subplot(1, 2, 2)

    plt.plot(
        history["test_accuracy"],
        marker="o"
    )

    plt.title("Test Accuracy")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy (%)")

    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / "training_results.png"
    )

    plt.show()


# ============================================================
# 12. MAIN FUNCTION
# ============================================================

def main():

    start_time = time.time()

    # Hugging Face exploration
    hf_dataset = explore_huggingface()

    # NumPy convolution and pooling
    demonstrate_operations()

    # Prepare datasets
    train_dataset = CIFAR10Dataset(
        hf_dataset["train"]
    )

    test_dataset = CIFAR10Dataset(
        hf_dataset["test"]
    )

    # Use subsets to keep training manageable
    train_dataset = Subset(
        train_dataset,
        range(min(TRAIN_LIMIT, len(train_dataset)))
    )

    test_dataset = Subset(
        test_dataset,
        range(min(TEST_LIMIT, len(test_dataset)))
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=0,
        pin_memory=(DEVICE.type == "cuda")
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0,
        pin_memory=(DEVICE.type == "cuda")
    )

    # Create and train CNN
    model = CIFAR10CNN().to(DEVICE)

    print("\n===== CNN TRAINING =====")

    history = train_model(
        model,
        train_loader,
        test_loader
    )

    # Final evaluation
    accuracy = evaluate_model(
        model,
        test_loader
    )

    print("\nFinal Test Accuracy:", accuracy, "%")

    # Save model
    torch.save(
        model.state_dict(),
        OUTPUT_DIR / "cifar10_cnn.pth"
    )

    # Generate model card
    create_model_card(accuracy)

    # Plot results
    plot_results(history)

    print("\nTotal execution time:",
          round(time.time() - start_time, 2),
          "seconds")

    print("All outputs saved in:", OUTPUT_DIR.resolve())


if __name__ == "__main__":
    main()

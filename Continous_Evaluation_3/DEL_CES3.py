
import os
import csv
import copy
import numpy as np
import matplotlib.pyplot as plt

import torch
import torch.nn as nn
import torch.optim as optim

from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms, models


# ==========================================
# CONFIGURATION
# ==========================================

DATA_DIR = "./data"
OUTPUT_DIR = "./lab3_results"

TRAIN_SAMPLES = 5000
TEST_SAMPLES = 1000

EPOCHS = 5
BATCH_SIZE = 64
PRETRAINED_BATCH_SIZE = 32

LEARNING_RATE = 0.001

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

os.makedirs(OUTPUT_DIR, exist_ok=True)

print("Device:", DEVICE)

if DEVICE.type == "cuda":
    print("GPU:", torch.cuda.get_device_name(0))


# ==========================================
# CIFAR-10 DATASET
# ==========================================

CIFAR_MEAN = (0.4914, 0.4822, 0.4465)
CIFAR_STD = (0.2470, 0.2435, 0.2616)

train_transform = transforms.Compose([
    transforms.RandomCrop(32, padding=4),
    transforms.RandomHorizontalFlip(),
    transforms.ToTensor(),
    transforms.Normalize(CIFAR_MEAN, CIFAR_STD)
])

test_transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize(CIFAR_MEAN, CIFAR_STD)
])

train_dataset = datasets.CIFAR10(
    root=DATA_DIR,
    train=True,
    download=True,
    transform=train_transform
)

test_dataset = datasets.CIFAR10(
    root=DATA_DIR,
    train=False,
    download=True,
    transform=test_transform
)

# Use a fixed subset for reproducibility
generator = torch.Generator().manual_seed(42)

train_indices = torch.randperm(
    len(train_dataset), generator=generator
)[:TRAIN_SAMPLES].tolist()

test_indices = torch.randperm(
    len(test_dataset), generator=generator
)[:TEST_SAMPLES].tolist()

train_subset = Subset(train_dataset, train_indices)
test_subset = Subset(test_dataset, test_indices)

train_loader = DataLoader(
    train_subset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=0
)

test_loader = DataLoader(
    test_subset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0
)

class_names = train_dataset.classes

print("\nDataset loaded successfully")
print("Training images:", TRAIN_SAMPLES)
print("Testing images:", TEST_SAMPLES)


# ==========================================
# PLAIN CNN
# ==========================================

class PlainCNN(nn.Module):

    def __init__(self):
        super().__init__()

        self.features = nn.Sequential(

            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),

            nn.MaxPool2d(2),

            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),

            nn.MaxPool2d(2),

            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),

            nn.AdaptiveAvgPool2d((1, 1))
        )

        self.classifier = nn.Linear(128, 10)

    def forward(self, x):
        x = self.features(x)
        x = torch.flatten(x, 1)
        return self.classifier(x)


# ==========================================
# RESIDUAL BLOCK
# ==========================================

class ResidualBlock(nn.Module):

    def __init__(self, in_channels, out_channels, stride=1):

        super().__init__()

        self.conv1 = nn.Conv2d(
            in_channels,
            out_channels,
            kernel_size=3,
            stride=stride,
            padding=1,
            bias=False
        )

        self.bn1 = nn.BatchNorm2d(out_channels)

        self.conv2 = nn.Conv2d(
            out_channels,
            out_channels,
            kernel_size=3,
            padding=1,
            bias=False
        )

        self.bn2 = nn.BatchNorm2d(out_channels)

        if stride != 1 or in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv2d(
                    in_channels,
                    out_channels,
                    kernel_size=1,
                    stride=stride,
                    bias=False
                ),
                nn.BatchNorm2d(out_channels)
            )
        else:
            self.shortcut = nn.Identity()

        self.relu = nn.ReLU()

    def forward(self, x):

        identity = self.shortcut(x)

        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))

        out = out + identity

        return self.relu(out)


# ==========================================
# RESIDUAL CNN
# ==========================================

class ResidualCNN(nn.Module):

    def __init__(self):
        super().__init__()

        self.initial = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU()
        )

        self.layer1 = ResidualBlock(32, 32)
        self.layer2 = ResidualBlock(32, 64, stride=2)
        self.layer3 = ResidualBlock(64, 128, stride=2)

        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(128, 10)

    def forward(self, x):

        x = self.initial(x)

        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)

        x = self.pool(x)
        x = torch.flatten(x, 1)

        return self.fc(x)


# ==========================================
# TRAINING FUNCTION
# ==========================================

def train_model(model, train_loader, test_loader,
                epochs, learning_rate, model_name):

    model = model.to(DEVICE)

    criterion = nn.CrossEntropyLoss()

    optimizer = optim.Adam(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=learning_rate
    )

    history = {
        "train_loss": [],
        "test_accuracy": []
    }

    for epoch in range(epochs):

        model.train()

        running_loss = 0.0

        for images, labels in train_loader:

            images = images.to(DEVICE)
            labels = labels.to(DEVICE)

            optimizer.zero_grad()

            outputs = model(images)
            loss = criterion(outputs, labels)

            loss.backward()
            optimizer.step()

            running_loss += loss.item()

        average_loss = running_loss / len(train_loader)

        accuracy = evaluate_model(model, test_loader)

        history["train_loss"].append(average_loss)
        history["test_accuracy"].append(accuracy)

        print(
            f"{model_name} | "
            f"Epoch {epoch + 1}/{epochs} | "
            f"Loss: {average_loss:.4f} | "
            f"Test Accuracy: {accuracy:.2f}%"
        )

    return model, history


# ==========================================
# EVALUATION FUNCTION
# ==========================================

def evaluate_model(model, loader):

    model.eval()

    correct = 0
    total = 0

    with torch.no_grad():

        for images, labels in loader:

            images = images.to(DEVICE)
            labels = labels.to(DEVICE)

            outputs = model(images)

            _, predicted = torch.max(outputs, 1)

            total += labels.size(0)
            correct += (predicted == labels).sum().item()

    return 100 * correct / total


# ==========================================
# EXPERIMENT 1:
# PLAIN CNN VS RESIDUAL CNN
# ==========================================

print("\n========== PLAIN CNN ==========")

plain_model, plain_history = train_model(
    PlainCNN(),
    train_loader,
    test_loader,
    EPOCHS,
    LEARNING_RATE,
    "Plain CNN"
)

print("\n========== RESIDUAL CNN ==========")

residual_model, residual_history = train_model(
    ResidualCNN(),
    train_loader,
    test_loader,
    EPOCHS,
    LEARNING_RATE,
    "Residual CNN"
)

plain_accuracy = evaluate_model(plain_model, test_loader)
residual_accuracy = evaluate_model(residual_model, test_loader)

print("\n========== CNN COMPARISON ==========")

print(f"Plain CNN Accuracy: {plain_accuracy:.2f}%")
print(f"Residual CNN Accuracy: {residual_accuracy:.2f}%")


# ==========================================
# EXPERIMENT 2:
# PRETRAINED MOBILENETV3-SMALL
# ==========================================

pretrained_train_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.RandomHorizontalFlip(),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=(0.485, 0.456, 0.406),
        std=(0.229, 0.224, 0.225)
    )
])

pretrained_test_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=(0.485, 0.456, 0.406),
        std=(0.229, 0.224, 0.225)
    )
])

pretrained_train_dataset = datasets.CIFAR10(
    root=DATA_DIR,
    train=True,
    download=True,
    transform=pretrained_train_transform
)

pretrained_test_dataset = datasets.CIFAR10(
    root=DATA_DIR,
    train=False,
    download=True,
    transform=pretrained_test_transform
)

pretrained_train_subset = Subset(
    pretrained_train_dataset, train_indices
)

pretrained_test_subset = Subset(
    pretrained_test_dataset, test_indices
)

pretrained_train_loader = DataLoader(
    pretrained_train_subset,
    batch_size=PRETRAINED_BATCH_SIZE,
    shuffle=True,
    num_workers=0
)

pretrained_test_loader = DataLoader(
    pretrained_test_subset,
    batch_size=PRETRAINED_BATCH_SIZE,
    shuffle=False,
    num_workers=0
)


def create_pretrained_model():

    weights = models.MobileNet_V3_Small_Weights.DEFAULT

    model = models.mobilenet_v3_small(weights=weights)

    model.classifier[3] = nn.Linear(
        model.classifier[3].in_features,
        10
    )

    return model


# ==========================================
# FROZEN FEATURE EXTRACTION
# ==========================================

print("\n========== FROZEN FEATURE EXTRACTION ==========")

frozen_model = create_pretrained_model()

for parameter in frozen_model.features.parameters():
    parameter.requires_grad = False

frozen_model, frozen_history = train_model(
    frozen_model,
    pretrained_train_loader,
    pretrained_test_loader,
    EPOCHS,
    0.001,
    "Frozen MobileNetV3"
)

frozen_accuracy = evaluate_model(
    frozen_model,
    pretrained_test_loader
)

print(f"Frozen Feature Extraction Accuracy: {frozen_accuracy:.2f}%")


# ==========================================
# PARTIAL FINE-TUNING
# ==========================================

print("\n========== PARTIAL FINE-TUNING ==========")

finetuned_model = create_pretrained_model()

# Freeze all feature extraction layers first
for parameter in finetuned_model.features.parameters():
    parameter.requires_grad = False

# Unfreeze the final two feature blocks
for block in list(finetuned_model.features.children())[-2:]:
    for parameter in block.parameters():
        parameter.requires_grad = True

finetuned_model, finetuned_history = train_model(
    finetuned_model,
    pretrained_train_loader,
    pretrained_test_loader,
    EPOCHS,
    0.0001,
    "Partial Fine-Tuning"
)

finetuned_accuracy = evaluate_model(
    finetuned_model,
    pretrained_test_loader
)

print(f"Partial Fine-Tuning Accuracy: {finetuned_accuracy:.2f}%")


# ==========================================
# EXPERIMENT 3:
# ACCURACY COMPARISON
# ==========================================

model_names = [
    "Plain CNN",
    "Residual CNN",
    "Frozen MobileNet",
    "Partial Fine-Tuning"
]

accuracies = [
    plain_accuracy,
    residual_accuracy,
    frozen_accuracy,
    finetuned_accuracy
]

plt.figure(figsize=(10, 5))

bars = plt.bar(model_names, accuracies)

plt.title("CNN and Transfer Learning Accuracy Comparison")
plt.ylabel("Test Accuracy (%)")
plt.ylim(0, 100)
plt.xticks(rotation=15)

for bar, accuracy in zip(bars, accuracies):
    plt.text(
        bar.get_x() + bar.get_width() / 2,
        bar.get_height() + 1,
        f"{accuracy:.2f}%",
        ha="center"
    )

plt.tight_layout()
plt.savefig(
    os.path.join(OUTPUT_DIR, "accuracy_comparison.png")
)
plt.close()


# ==========================================
# TRAINING LOSS COMPARISON
# ==========================================

plt.figure(figsize=(9, 5))

plt.plot(
    plain_history["train_loss"],
    label="Plain CNN"
)

plt.plot(
    residual_history["train_loss"],
    label="Residual CNN"
)

plt.xlabel("Epoch")
plt.ylabel("Training Loss")
plt.title("Plain CNN vs Residual CNN Training Loss")
plt.legend()
plt.tight_layout()

plt.savefig(
    os.path.join(OUTPUT_DIR, "training_loss.png")
)
plt.close()


# ==========================================
# EXPERIMENT 4:
# VISUALIZE FEATURE MAPS
# ==========================================

def visualize_feature_maps(model, image):

    model.eval()

    activation = {}

    def hook(module, input, output):
        activation["features"] = output.detach()

    # Capture output from the final residual block
    handle = model.layer3.register_forward_hook(hook)

    with torch.no_grad():
        model(image.unsqueeze(0).to(DEVICE))

    handle.remove()

    feature_maps = activation["features"][0].cpu()

    plt.figure(figsize=(10, 8))

    for i in range(min(16, feature_maps.shape[0])):

        plt.subplot(4, 4, i + 1)

        plt.imshow(feature_maps[i], cmap="viridis")
        plt.axis("off")
        plt.title(f"Map {i + 1}")

    plt.suptitle("Residual CNN Feature Maps")
    plt.tight_layout()

    plt.savefig(
        os.path.join(OUTPUT_DIR, "feature_maps.png")
    )
    plt.close()


sample_image, sample_label = test_subset[0]

visualize_feature_maps(
    residual_model,
    sample_image
)


# ==========================================
# EXPERIMENT 5:
# GRAD-CAM
# ==========================================

def generate_gradcam(model, image):

    model.eval()

    target_layer = model.features[-1]

    activation = {}

    def hook(module, input, output):
        activation["features"] = output
        output.retain_grad()

    handle = target_layer.register_forward_hook(hook)

    input_tensor = image.unsqueeze(0).to(DEVICE)

    model.zero_grad()

    output = model(input_tensor)

    predicted_class = output.argmax(dim=1).item()

    score = output[0, predicted_class]
    score.backward()

    feature_map = activation["features"].detach()
    gradients = activation["features"].grad.detach()

    weights = gradients.mean(dim=(2, 3), keepdim=True)

    cam = (weights * feature_map).sum(dim=1)
    cam = torch.relu(cam)

    cam = cam.squeeze().cpu().numpy()

    cam = cam - cam.min()
    cam = cam / (cam.max() + 1e-8)

    handle.remove()

    return cam, predicted_class


print("\n========== GENERATING GRAD-CAM ==========")

# Use a correctly shaped 224x224 image
gradcam_image, gradcam_label = pretrained_test_subset[0]

cam, predicted_class = generate_gradcam(
    finetuned_model,
    gradcam_image
)

# Convert normalized image back to displayable RGB
mean = np.array([0.485, 0.456, 0.406])
std = np.array([0.229, 0.224, 0.225])

display_image = gradcam_image.permute(1, 2, 0).numpy()
display_image = display_image * std + mean
display_image = np.clip(display_image, 0, 1)

plt.figure(figsize=(10, 5))

plt.subplot(1, 2, 1)
plt.imshow(display_image)
plt.title("Original Image")
plt.axis("off")

plt.subplot(1, 2, 2)
plt.imshow(display_image)
plt.imshow(
    cam,
    cmap="jet",
    alpha=0.45,
    extent=(0, 224, 224, 0)
)
plt.title(
    f"Grad-CAM: {class_names[predicted_class]}"
)
plt.axis("off")

plt.tight_layout()

plt.savefig(
    os.path.join(OUTPUT_DIR, "gradcam.png")
)
plt.close()


# ==========================================
# SAVE EXPERIMENT RESULTS
# ==========================================

with open(
    os.path.join(OUTPUT_DIR, "results.csv"),
    "w",
    newline=""
) as file:

    writer = csv.writer(file)

    writer.writerow(["Model", "Test Accuracy (%)"])

    for name, accuracy in zip(model_names, accuracies):
        writer.writerow([name, f"{accuracy:.2f}"])


torch.save(
    residual_model.state_dict(),
    os.path.join(OUTPUT_DIR, "residual_cnn.pth")
)

torch.save(
    finetuned_model.state_dict(),
    os.path.join(OUTPUT_DIR, "mobilenet_finetuned.pth")
)

print("\n========== FINAL RESULTS ==========")

for name, accuracy in zip(model_names, accuracies):
    print(f"{name}: {accuracy:.2f}%")

print("\nAll experiments completed.")
print("Results saved in:", OUTPUT_DIR)

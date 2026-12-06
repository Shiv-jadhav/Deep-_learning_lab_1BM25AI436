
import torch
import torch.nn as nn
import torch.optim as optim
import torchvision
import torchvision.transforms as transforms
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
import random
import time
import copy
import os

from torch.utils.data import DataLoader, Subset

# ==========================================
# 1. CONFIGURATION
# ==========================================

SEED = 42
BATCH_SIZE = 128
EPOCHS = 4
DATA_PATH = "./data"
RESULT_PATH = "./results"

os.makedirs(RESULT_PATH, exist_ok=True)

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

print("Device:", device)


# ==========================================
# 2. LOAD FASHION-MNIST DATASET
# ==========================================

transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.5,), (0.5,))
])

augmentation_transform = transforms.Compose([
    transforms.RandomHorizontalFlip(),
    transforms.RandomRotation(10),
    transforms.ToTensor(),
    transforms.Normalize((0.5,), (0.5,))
])

train_dataset = torchvision.datasets.FashionMNIST(
    root=DATA_PATH,
    train=True,
    download=True,
    transform=transform
)

augmented_dataset = torchvision.datasets.FashionMNIST(
    root=DATA_PATH,
    train=True,
    download=True,
    transform=augmentation_transform
)

test_dataset = torchvision.datasets.FashionMNIST(
    root=DATA_PATH,
    train=False,
    download=True,
    transform=transform
)

# Select a small reproducible subset
indices = torch.randperm(
    len(train_dataset),
    generator=torch.Generator().manual_seed(SEED)
).tolist()

train_indices = indices[:2000]
val_indices = indices[2000:2500]
test_indices = list(range(1000))

train_data = Subset(train_dataset, train_indices)
val_data = Subset(train_dataset, val_indices)
augmented_train_data = Subset(augmented_dataset, train_indices)
test_data = Subset(test_dataset, test_indices)

train_loader = DataLoader(
    train_data, batch_size=BATCH_SIZE, shuffle=True
)

val_loader = DataLoader(
    val_data, batch_size=BATCH_SIZE, shuffle=False
)

test_loader = DataLoader(
    test_data, batch_size=BATCH_SIZE, shuffle=False
)

augmented_loader = DataLoader(
    augmented_train_data, batch_size=BATCH_SIZE, shuffle=True
)

print("Training images:", len(train_data))
print("Validation images:", len(val_data))
print("Testing images:", len(test_data))


# ==========================================
# 3. PLAIN MLP MODEL
# ==========================================

class MLP(nn.Module):

    def __init__(self, dropout=0.0):
        super().__init__()

        self.layers = nn.Sequential(
            nn.Flatten(),
            nn.Linear(784, 128),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(64, 10)
        )

    def forward(self, x):
        return self.layers(x)


# ==========================================
# 4. RESIDUAL MLP MODEL
# ==========================================

class ResidualBlock(nn.Module):

    def __init__(self, size):
        super().__init__()

        self.layers = nn.Sequential(
            nn.Linear(size, size),
            nn.ReLU(),
            nn.Linear(size, size)
        )

        self.relu = nn.ReLU()

    def forward(self, x):
        return self.relu(x + self.layers(x))


class ResidualMLP(nn.Module):

    def __init__(self):
        super().__init__()

        self.flatten = nn.Flatten()
        self.input_layer = nn.Linear(784, 128)

        self.block1 = ResidualBlock(128)
        self.block2 = ResidualBlock(128)

        self.output_layer = nn.Linear(128, 10)

    def forward(self, x):

        x = self.flatten(x)
        x = torch.relu(self.input_layer(x))

        x = self.block1(x)
        x = self.block2(x)

        return self.output_layer(x)


# ==========================================
# 5. TRAINING FUNCTION
# ==========================================

def train_one_epoch(model, loader, criterion, optimizer):

    model.train()

    total_loss = 0
    correct = 0
    total = 0

    for images, labels in loader:

        images = images.to(device)
        labels = labels.to(device)

        optimizer.zero_grad()

        outputs = model(images)

        loss = criterion(outputs, labels)

        loss.backward()
        optimizer.step()

        total_loss += loss.item() * labels.size(0)

        predictions = outputs.argmax(dim=1)

        correct += (predictions == labels).sum().item()
        total += labels.size(0)

    return total_loss / total, correct / total


# ==========================================
# 6. EVALUATION FUNCTION
# ==========================================

def evaluate(model, loader, criterion):

    model.eval()

    total_loss = 0
    correct = 0
    total = 0

    with torch.no_grad():

        for images, labels in loader:

            images = images.to(device)
            labels = labels.to(device)

            outputs = model(images)

            loss = criterion(outputs, labels)

            total_loss += loss.item() * labels.size(0)

            predictions = outputs.argmax(dim=1)

            correct += (predictions == labels).sum().item()
            total += labels.size(0)

    return total_loss / total, correct / total


# ==========================================
# 7. GRADIENT DESCENT COMPARISON
# ==========================================

def gradient_descent_experiment(batch_size, name):

    loader = DataLoader(
        train_data,
        batch_size=batch_size,
        shuffle=True
    )

    model = MLP().to(device)

    criterion = nn.CrossEntropyLoss()

    optimizer = optim.SGD(
        model.parameters(),
        lr=0.01
    )

    start = time.time()

    for epoch in range(2):

        loss, accuracy = train_one_epoch(
            model, loader, criterion, optimizer
        )

        print(name, "Epoch:", epoch + 1, "Loss:", round(loss, 4))

    elapsed = time.time() - start

    test_loss, test_accuracy = evaluate(
        model, test_loader, criterion
    )

    return {
        "Method": name,
        "Batch Size": batch_size,
        "Test Accuracy": test_accuracy,
        "Time": elapsed
    }


# ==========================================
# 8. OPTIMIZER COMPARISON
# ==========================================

def optimizer_experiment(name, schedule_name):

    model = MLP().to(device)

    criterion = nn.CrossEntropyLoss()

    learning_rates = {
        "SGD Momentum": 0.01,
        "Nesterov": 0.01,
        "RMSprop": 0.001,
        "Adam": 0.001
    }

    lr = learning_rates[name]

    if name == "SGD Momentum":

        optimizer = optim.SGD(
            model.parameters(), lr=lr, momentum=0.9
        )

    elif name == "Nesterov":

        optimizer = optim.SGD(
            model.parameters(),
            lr=lr,
            momentum=0.9,
            nesterov=True
        )

    elif name == "RMSprop":

        optimizer = optim.RMSprop(
            model.parameters(), lr=lr
        )

    else:

        optimizer = optim.Adam(
            model.parameters(), lr=lr
        )

    if schedule_name == "Cosine":

        scheduler = optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=EPOCHS
        )

    else:
        scheduler = None

    for epoch in range(EPOCHS):

        loss, accuracy = train_one_epoch(
            model, train_loader, criterion, optimizer
        )

        if scheduler is not None:
            scheduler.step()

        print(
            name, schedule_name,
            "Epoch:", epoch + 1,
            "Loss:", round(loss, 4)
        )

    test_loss, test_accuracy = evaluate(
        model, test_loader, criterion
    )

    return {
        "Optimizer": name,
        "Schedule": schedule_name,
        "Test Accuracy": test_accuracy
    }


# ==========================================
# 9. OVERFITTING ANALYSIS
# ==========================================

def overfitting_experiment():

    model = MLP().to(device)

    criterion = nn.CrossEntropyLoss()

    optimizer = optim.Adam(
        model.parameters(), lr=0.001
    )

    train_losses = []
    val_losses = []

    for epoch in range(15):

        train_loss, train_acc = train_one_epoch(
            model, train_loader, criterion, optimizer
        )

        val_loss, val_acc = evaluate(
            model, val_loader, criterion
        )

        train_losses.append(train_loss)
        val_losses.append(val_loss)

        print(
            "Epoch:", epoch + 1,
            "Train Loss:", round(train_loss, 4),
            "Validation Loss:", round(val_loss, 4)
        )

    plt.figure(figsize=(8, 5))

    plt.plot(train_losses, label="Training Loss")
    plt.plot(val_losses, label="Validation Loss")

    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("Overfitting Analysis")

    plt.legend()
    plt.grid()

    plt.savefig(RESULT_PATH + "/overfitting.png")
    plt.show()


# ==========================================
# 10. REGULARIZATION COMPARISON
# ==========================================

def regularization_experiment(dropout, weight_decay, name):

    model = MLP(dropout=dropout).to(device)

    criterion = nn.CrossEntropyLoss()

    optimizer = optim.Adam(
        model.parameters(),
        lr=0.001,
        weight_decay=weight_decay
    )

    for epoch in range(4):

        loss, accuracy = train_one_epoch(
            model, train_loader, criterion, optimizer
        )

    test_loss, test_accuracy = evaluate(
        model, test_loader, criterion
    )

    return {
        "Method": name,
        "Dropout": dropout,
        "Weight Decay": weight_decay,
        "Test Accuracy": test_accuracy
    }


# ==========================================
# 11. DATA AUGMENTATION
# ==========================================

def data_augmentation_experiment():

    model = MLP().to(device)

    criterion = nn.CrossEntropyLoss()

    optimizer = optim.Adam(
        model.parameters(), lr=0.001
    )

    for epoch in range(4):

        loss, accuracy = train_one_epoch(
            model, augmented_loader, criterion, optimizer
        )

        print("Augmentation Epoch:", epoch + 1, "Loss:", round(loss, 4))

    test_loss, test_accuracy = evaluate(
        model, test_loader, criterion
    )

    return {
        "Method": "Data Augmentation",
        "Test Accuracy": test_accuracy
    }


# ==========================================
# 12. EARLY STOPPING
# ==========================================

def early_stopping_experiment():

    model = MLP().to(device)

    criterion = nn.CrossEntropyLoss()

    optimizer = optim.Adam(
        model.parameters(), lr=0.001
    )

    best_loss = float("inf")
    patience = 3
    counter = 0

    best_weights = copy.deepcopy(model.state_dict())

    for epoch in range(15):

        train_loss, train_acc = train_one_epoch(
            model, train_loader, criterion, optimizer
        )

        val_loss, val_acc = evaluate(
            model, val_loader, criterion
        )

        print(
            "Epoch:", epoch + 1,
            "Validation Loss:", round(val_loss, 4)
        )

        if val_loss < best_loss:

            best_loss = val_loss
            best_weights = copy.deepcopy(model.state_dict())
            counter = 0

        else:

            counter += 1

        if counter >= patience:

            print("Early stopping triggered!")
            break

    model.load_state_dict(best_weights)

    test_loss, test_accuracy = evaluate(
        model, test_loader, criterion
    )

    return {
        "Method": "Early Stopping",
        "Test Accuracy": test_accuracy
    }


# ==========================================
# 13. PLAIN VS RESIDUAL MLP
# ==========================================

def architecture_experiment(model, name):

    model = model.to(device)

    criterion = nn.CrossEntropyLoss()

    optimizer = optim.Adam(
        model.parameters(), lr=0.001
    )

    start = time.time()

    for epoch in range(4):

        loss, accuracy = train_one_epoch(
            model, train_loader, criterion, optimizer
        )

        print(
            name, "Epoch:", epoch + 1,
            "Loss:", round(loss, 4)
        )

    elapsed = time.time() - start

    test_loss, test_accuracy = evaluate(
        model, test_loader, criterion
    )

    return {
        "Architecture": name,
        "Test Accuracy": test_accuracy,
        "Training Time": elapsed
    }


# ==========================================
# 14. MAIN EXECUTION
# ==========================================

if __name__ == "__main__":

    gd_results = []

    print("\n===== GRADIENT DESCENT =====")

    gd_results.append(
        gradient_descent_experiment(2000, "Batch GD")
    )

    gd_results.append(
        gradient_descent_experiment(1, "Stochastic GD")
    )

    gd_results.append(
        gradient_descent_experiment(128, "Mini-batch GD")
    )

    print(pd.DataFrame(gd_results))


    print("\n===== OPTIMIZER COMPARISON =====")

    optimizer_results = []

    for optimizer_name in [
        "SGD Momentum", "Nesterov", "RMSprop", "Adam"
    ]:

        for schedule in ["Constant", "Cosine"]:

            optimizer_results.append(
                optimizer_experiment(optimizer_name, schedule)
            )

    print(pd.DataFrame(optimizer_results))


    print("\n===== OVERFITTING ANALYSIS =====")

    overfitting_experiment()


    print("\n===== REGULARIZATION =====")

    regularization_results = []

    regularization_results.append(
        regularization_experiment(0, 0, "Baseline")
    )

    regularization_results.append(
        regularization_experiment(0.3, 0, "Dropout")
    )

    regularization_results.append(
        regularization_experiment(0, 0.0001, "L2 Regularization")
    )

    regularization_results.append(
        data_augmentation_experiment()
    )

    print(pd.DataFrame(regularization_results))


    print("\n===== EARLY STOPPING =====")

    print(early_stopping_experiment())


    print("\n===== ARCHITECTURE COMPARISON =====")

    architecture_results = []

    architecture_results.append(
        architecture_experiment(MLP(), "Plain MLP")
    )

    architecture_results.append(
        architecture_experiment(ResidualMLP(), "Residual MLP")
    )

    print(pd.DataFrame(architecture_results))


    print("\n===== EXPERIMENT COMPLETED =====")

    # Save result tables
    pd.DataFrame(gd_results).to_csv(
        RESULT_PATH + "/gradient_descent.csv", index=False
    )

    pd.DataFrame(optimizer_results).to_csv(
        RESULT_PATH + "/optimizers.csv", index=False
    )

    pd.DataFrame(regularization_results).to_csv(
        RESULT_PATH + "/regularization.csv", index=False
    )

    pd.DataFrame(architecture_results).to_csv(
        RESULT_PATH + "/architectures.csv", index=False
    )

    print("All results saved in the results folder.")

"""Лабораторная работа 1, вариант 12: Fashion-MNIST (28x28), оптимизатор Adadelta."""
import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib.pyplot as plt
from torchvision import datasets, transforms
from torch.utils.data import DataLoader

EPOCHS = 10
BATCH = 64
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
CLASSES = ["T-shirt/top", "Trouser", "Pullover", "Dress", "Coat",
           "Sandal", "Shirt", "Sneaker", "Bag", "Ankle boot"]


class Net(nn.Module):
    """Простая СНС: 2 свёрточных слоя, подвыборка, 2 полносвязных слоя."""
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 32, 3)    # 28x28 -> 26x26
        self.conv2 = nn.Conv2d(32, 64, 3)   # 26x26 -> 24x24
        self.drop1 = nn.Dropout(0.25)
        self.drop2 = nn.Dropout(0.5)
        self.fc1 = nn.Linear(64 * 12 * 12, 128)  # после MaxPool 24x24 -> 12x12
        self.fc2 = nn.Linear(128, 10)

    def forward(self, x):
        x = F.relu(self.conv1(x))
        x = F.relu(self.conv2(x))
        x = F.max_pool2d(x, 2)
        x = self.drop1(x)
        x = torch.flatten(x, 1)
        x = self.drop2(F.relu(self.fc1(x)))
        return self.fc2(x)


def main():
    tf = transforms.Compose([transforms.ToTensor(),
                             transforms.Normalize((0.2860,), (0.3530,))])
    train_ds = datasets.FashionMNIST("data", train=True, download=True, transform=tf)
    test_ds = datasets.FashionMNIST("data", train=False, download=True, transform=tf)
    train_dl = DataLoader(train_ds, batch_size=BATCH, shuffle=True)
    test_dl = DataLoader(test_ds, batch_size=1000)

    model = Net().to(DEVICE)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adadelta(model.parameters(), lr=1.0)  # Adadelta по варианту

    train_losses, test_losses, test_accs = [], [], []
    for epoch in range(1, EPOCHS + 1):
        model.train()
        total = 0.0
        for x, y in train_dl:
            x, y = x.to(DEVICE), y.to(DEVICE)
            optimizer.zero_grad()
            loss = criterion(model(x), y)
            loss.backward()
            optimizer.step()
            total += loss.item() * x.size(0)
        train_losses.append(total / len(train_ds))

        model.eval()
        t_loss, correct = 0.0, 0
        with torch.no_grad():
            for x, y in test_dl:
                x, y = x.to(DEVICE), y.to(DEVICE)
                out = model(x)
                t_loss += criterion(out, y).item() * x.size(0)
                correct += (out.argmax(1) == y).sum().item()
        test_losses.append(t_loss / len(test_ds))
        test_accs.append(100 * correct / len(test_ds))
        print(f"Epoch {epoch}/{EPOCHS}  train loss {train_losses[-1]:.4f}  "
              f"test loss {test_losses[-1]:.4f}  test acc {test_accs[-1]:.2f}%")

    torch.save(model.state_dict(), "fashion_cnn.pth")
    print(f"Итоговая точность на тестовой выборке: {test_accs[-1]:.2f}%")

    # график ошибки
    epochs = range(1, EPOCHS + 1)
    plt.figure()
    plt.plot(epochs, train_losses, label="train")
    plt.plot(epochs, test_losses, label="test")
    plt.title("Loss (Fashion-MNIST, Adadelta)")
    plt.xlabel("epoch"); plt.ylabel("loss"); plt.legend()
    plt.savefig("loss.png", dpi=150, bbox_inches="tight")

    # предсказания на 8 тестовых изображениях (сверху - истина, снизу - предсказание)
    model.eval()
    fig, axes = plt.subplots(2, 4, figsize=(10, 5.5))
    for ax, i in zip(axes.flat, range(8)):
        img, label = test_ds[i]
        with torch.no_grad():
            pred = model(img.unsqueeze(0).to(DEVICE)).argmax(1).item()
        ax.imshow(img.squeeze(), cmap="gray")
        ax.set_title(f"{CLASSES[label]}\n{CLASSES[pred]}", fontsize=9)
        ax.axis("off")
    plt.savefig("predictions.png", dpi=150, bbox_inches="tight")


if __name__ == "__main__":
    main()

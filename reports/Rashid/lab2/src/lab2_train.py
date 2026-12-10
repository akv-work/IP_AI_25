"""Лабораторная работа 2, вариант 12: Fashion-MNIST, Adadelta, MobileNet v3 (предобученная на ImageNet).
Запускать в той же папке, где лежат lab1_train.py и fashion_cnn.pth (для сравнения с ЛР1)."""
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
from torchvision import datasets, transforms, models
from torch.utils.data import DataLoader
from lab1_train import Net as CustomNet

EPOCHS = 3
BATCH = 128
SIZE = 64          # 28x28 -> 64x64 (быстрее, чем 224, и достаточно для MobileNet)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Одноканальное изображение -> 3 канала (копирование канала), ресайз, нормализация ImageNet
tf_pre = transforms.Compose([
    transforms.Resize(SIZE),
    transforms.Grayscale(num_output_channels=3),
    transforms.ToTensor(),
    transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
])
tf_custom = transforms.Compose([transforms.ToTensor(), transforms.Normalize((0.2860,), (0.3530,))])


def build_model():
    model = models.mobilenet_v3_small(weights=models.MobileNet_V3_Small_Weights.IMAGENET1K_V1)
    in_f = model.classifier[3].in_features
    model.classifier[3] = nn.Linear(in_f, 10)   # заменяем последний слой 1000 -> 10 классов
    return model


@torch.no_grad()
def evaluate(model, loader, criterion):
    model.eval()
    loss, correct, n = 0.0, 0, 0
    for x, y in loader:
        x, y = x.to(DEVICE), y.to(DEVICE)
        out = model(x)
        loss += criterion(out, y).item() * x.size(0)
        correct += (out.argmax(1) == y).sum().item()
        n += x.size(0)
    return loss / n, 100 * correct / n


def main():
    train_ds = datasets.FashionMNIST("data", train=True, download=True, transform=tf_pre)
    test_ds = datasets.FashionMNIST("data", train=False, download=True, transform=tf_pre)
    train_dl = DataLoader(train_ds, batch_size=BATCH, shuffle=True)
    test_dl = DataLoader(test_ds, batch_size=500)

    model = build_model().to(DEVICE)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adadelta(model.parameters(), lr=1.0)  # тот же оптимизатор, что в ЛР1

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
        tl, ta = evaluate(model, test_dl, criterion)
        test_losses.append(tl); test_accs.append(ta)
        print(f"Epoch {epoch}/{EPOCHS}  train loss {train_losses[-1]:.4f}  test loss {tl:.4f}  test acc {ta:.2f}%")

    torch.save(model.state_dict(), "fashion_mobilenetv3.pth")

    # график ошибки
    plt.figure()
    plt.plot(range(1, EPOCHS + 1), train_losses, label="train")
    plt.plot(range(1, EPOCHS + 1), test_losses, label="test")
    plt.title("Loss (Fashion-MNIST, MobileNetV3, Adadelta)")
    plt.xlabel("epoch"); plt.ylabel("loss"); plt.legend()
    plt.savefig("loss_lab2.png", dpi=150, bbox_inches="tight")

    # сравнение с кастомной сетью из ЛР1
    custom = CustomNet().to(DEVICE)
    custom.load_state_dict(torch.load("fashion_cnn.pth", map_location=DEVICE))
    custom_test = datasets.FashionMNIST("data", train=False, download=True, transform=tf_custom)
    _, acc_custom = evaluate(custom, DataLoader(custom_test, batch_size=500), criterion)
    print("\n--- Сравнение ---")
    print(f"Кастомная CNN (ЛР1):      {acc_custom:.2f}%")
    print(f"MobileNetV3-Small (ЛР2):  {test_accs[-1]:.2f}%")


if __name__ == "__main__":
    main()

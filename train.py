"""Train the digit CNN on MNIST and save the best weights.

Usage:
    python train.py --epochs 10
"""
import argparse

import torch
from torch import nn

from data import get_loaders
from model import DigitCNN


def pick_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def train_one_epoch(model, loader, optimizer, scheduler, loss_fn, device) -> float:
    model.train()
    total_loss = 0.0
    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        optimizer.zero_grad()
        loss = loss_fn(model(images), labels)
        loss.backward()
        optimizer.step()
        scheduler.step()  # OneCycleLR updates every batch
        total_loss += loss.item() * images.size(0)
    return total_loss / len(loader.dataset)


@torch.no_grad()
def evaluate(model, loader, device) -> float:
    """Return accuracy (0-1) on the given loader."""
    model.eval()
    correct = 0
    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        correct += (model(images).argmax(dim=1) == labels).sum().item()
    return correct / len(loader.dataset)


def main():
    parser = argparse.ArgumentParser(description="Train a CNN on MNIST.")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--out", default="mnist_cnn.pt", help="where to save the best model")
    args = parser.parse_args()

    torch.manual_seed(42)
    device = pick_device()
    print(f"Using device: {device}")

    train_loader, test_loader = get_loaders(args.data_dir, args.batch_size)
    model = DigitCNN().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=args.lr * 3, steps_per_epoch=len(train_loader), epochs=args.epochs
    )
    loss_fn = nn.CrossEntropyLoss()

    best_acc = 0.0
    for epoch in range(1, args.epochs + 1):
        loss = train_one_epoch(model, train_loader, optimizer, scheduler, loss_fn, device)
        acc = evaluate(model, test_loader, device)
        marker = ""
        if acc > best_acc:
            best_acc = acc
            torch.save(model.state_dict(), args.out)
            marker = "  (saved)"
        print(f"Epoch {epoch:2d}/{args.epochs}  loss {loss:.4f}  test accuracy {acc:.2%}{marker}")

    print(f"Best test accuracy: {best_acc:.2%}  ->  {args.out}")


if __name__ == "__main__":
    main()

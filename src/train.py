import csv
import random
from time import perf_counter

import numpy as np
import torch
from torch import nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import ReduceLROnPlateau

from src.config import NUM_CLASSES, PROJECT_ROOT, RANDOM_SEED, RESULTS_DIR
from src.data.dataloader import get_dataloaders
from src.model import Net


EPOCHS = 30
LEARNING_RATE = 0.001
WEIGHT_DECAY = 0.0001
PATIENCE = 5

MODEL_PATH = PROJECT_ROOT / "models" / "best_model.pth"
HISTORY_PATH = RESULTS_DIR / "training" / "training_history.csv"


def run_epoch(model, loader, criterion, device, optimizer=None):
    training = optimizer is not None
    model.train(training)

    total_loss = 0.0
    correct = 0
    total = 0

    with torch.set_grad_enabled(training):
        for images, labels in loader:
            images = images.to(device)
            labels = labels.to(device)

            if training:
                optimizer.zero_grad(set_to_none=True)

            logits = model(images)
            loss = criterion(logits, labels)

            if training:
                loss.backward()
                optimizer.step()

            total += labels.size(0)
            total_loss += loss.item() * labels.size(0)
            correct += (logits.argmax(dim=1) == labels).sum().item()

    if total == 0:
        raise ValueError("DataLoader không có mẫu nào.")

    return total_loss / total, 100 * correct / total


def main():
    random.seed(RANDOM_SEED)
    np.random.seed(RANDOM_SEED)
    torch.manual_seed(RANDOM_SEED)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = Net().to(device)

    if NUM_CLASSES != 47 or model.fc2.out_features != NUM_CLASSES:
        raise ValueError(
            "EMNIST Balanced yêu cầu config và fc2 cùng có 47 lớp."
        )

    train_loader, val_loader, _ = get_dataloaders()

    print(f"Device: {device} | Batch size: {train_loader.batch_size}")
    print(f"Train: {len(train_loader.dataset)} | Val: {len(val_loader.dataset)}")

    criterion = nn.CrossEntropyLoss()

    optimizer = AdamW(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY
    )

    scheduler = ReduceLROnPlateau(
        optimizer,
        mode="max",
        factor=0.5,
        patience=2,
        threshold=0.0
    )

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    HISTORY_PATH.parent.mkdir(parents=True, exist_ok=True)

    best_acc = -1.0
    best_epoch = 0

    with HISTORY_PATH.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)

        writer.writerow([
            "epoch",
            "train_loss",
            "train_acc",
            "val_loss",
            "val_acc",
            "learning_rate",
            "time_seconds"
        ])

        for epoch in range(1, EPOCHS + 1):
            start = perf_counter()
            lr = optimizer.param_groups[0]["lr"]

            train_loss, train_acc = run_epoch(
                model, train_loader, criterion, device, optimizer
            )

            val_loss, val_acc = run_epoch(
                model, val_loader, criterion, device
            )

            elapsed = perf_counter() - start

            if val_acc > best_acc:
                best_acc = val_acc
                best_epoch = epoch

                torch.save(model.state_dict(), MODEL_PATH)

            writer.writerow([
                epoch,
                train_loss,
                train_acc,
                val_loss,
                val_acc,
                lr,
                elapsed
            ])

            file.flush()

            print(
                f"Epoch {epoch:02d}/{EPOCHS} | "
                f"Train: {train_loss:.4f}, {train_acc:.2f}% | "
                f"Val: {val_loss:.4f}, {val_acc:.2f}% | "
                f"LR: {lr:.2e} | {elapsed:.1f}s"
            )

            scheduler.step(val_acc)

            if epoch - best_epoch >= PATIENCE:
                print(f"Dừng sớm sau {PATIENCE} epoch không cải thiện.")
                break

    print(f"Val Accuracy tốt nhất: {best_acc:.2f}% tại epoch {best_epoch}")
    print(f"Trọng số: {MODEL_PATH}")
    print(f"Lịch sử: {HISTORY_PATH}")


if __name__ == "__main__":
    main()
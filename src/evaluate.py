import csv
import json
from time import perf_counter

import torch
from sklearn.metrics import classification_report
from torch import nn
from torch.utils.data import DataLoader, SequentialSampler

from src.config import CLASS_NAMES, DATASET_NAME, MODEL_PATH, NUM_CLASSES, RESULTS_DIR
from src.data.dataloader import get_dataloaders
from src.model import Net


@torch.inference_mode()
def run_inference(model: nn.Module, test_loader: DataLoader, device: torch.device) -> tuple[list[dict], float, float]:
    if not isinstance(test_loader.sampler, SequentialSampler) or test_loader.drop_last:
        raise ValueError("Test phải giữ nguyên thứ tự và lấy đủ tất cả ảnh.")

    model.eval()
    criterion = nn.CrossEntropyLoss(reduction="sum")
    total_loss = 0.0
    inference_seconds = 0.0
    predictions = []

    for batch_index, (images, labels) in enumerate(test_loader):
        images = images.to(device)
        targets = labels.to(device)

        if batch_index == 0:
            model(images)  # Khởi động trước khi đo thời gian.
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        start = perf_counter()
        logits = model(images)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        inference_seconds += perf_counter() - start

        total_loss += criterion(logits, targets).item()
        confidence, predicted = logits.softmax(dim=1).max(dim=1)
        for true, pred, score in zip(labels.tolist(), predicted.tolist(), confidence.tolist()):
            predictions.append({
                "sample_index": len(predictions),
                "true_label": true,
                "true_character": CLASS_NAMES[true],
                "predicted_label": pred,
                "predicted_character": CLASS_NAMES[pred],
                "confidence": score,
                "is_correct": true == pred,
            })

    if not predictions or len(predictions) != len(test_loader.dataset):
        raise ValueError("Số dự đoán không khớp với số ảnh Test.")
    return predictions, total_loss / len(predictions), inference_seconds

#Tính các chỉ số chung, từng lớp và hai kiểu trung bình bằng scikit-learn.
def build_report(predictions: list[dict]) -> tuple[dict, list[dict]]:
    report = classification_report(
        [row["true_label"] for row in predictions],
        [row["predicted_label"] for row in predictions],
        labels=range(NUM_CLASSES),
        target_names=CLASS_NAMES,
        output_dict=True,
        zero_division=0,
    )
    scores = {}
    for name in (*CLASS_NAMES, "macro avg", "weighted avg"):
        values = report[name]
        scores[name] = {
            "precision": values["precision"],
            "recall": values["recall"],
            "f1_score": values["f1-score"],
            "support": int(values["support"]),
        }

    rows = [
        {"class_id": label, "character": char, **scores[char]}
        for label, char in enumerate(CLASS_NAMES)
    ]
    rows.append({"class_id": "", "character": "Macro Average", **scores["macro avg"]})
    rows.append({"class_id": "", "character": "Weighted Average", **scores["weighted avg"]})

    correct = sum(row["is_correct"] for row in predictions)
    metrics = {
        "num_samples": len(predictions),
        "correct": correct,
        "incorrect": len(predictions) - correct,
        "accuracy": report["accuracy"],
        "macro_avg": scores["macro avg"],
        "weighted_avg": scores["weighted avg"],
    }
    return metrics, rows

# Lưu chỉ số tổng thể, báo cáo từng lớp và dự đoán từng ảnh
def save_results(metrics: dict, report: list[dict], predictions: list[dict]) -> None:
    output_dir = RESULTS_DIR / "evaluation"
    output_dir.mkdir(parents=True, exist_ok=True)
    with (output_dir / "test_metrics.json").open("w", encoding="utf-8") as file:
        json.dump(metrics, file, ensure_ascii=False, indent=4, allow_nan=False)

    for name, rows in [("classification_report.csv", report), ("predictions.csv", predictions)]:
        with (output_dir / name).open("w", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)

# Nạp trọng số tốt nhất theo Validation Accuracy và đánh giá trên Test
def main() -> None:
    if not MODEL_PATH.is_file():
        raise FileNotFoundError(f"Không tìm thấy trọng số đã huấn luyện tại {MODEL_PATH}.")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = Net()
    model.load_state_dict(torch.load(MODEL_PATH, map_location="cpu", weights_only=True))
    model.to(device)
    _, _, test_loader = get_dataloaders()

    predictions, test_loss, seconds = run_inference(model, test_loader, device)
    metrics, report = build_report(predictions)
    metrics.update({
        "dataset": DATASET_NAME,
        "device": str(device),
        "device_name": torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU",
        "batch_size": test_loader.batch_size,
        "test_loss": test_loss,
        "total_inference_seconds": seconds,
        "average_inference_ms": 1000 * seconds / len(predictions),
        "fps": len(predictions) / seconds,
    })
    save_results(metrics, report, predictions)
    print(f"Test Loss: {test_loss:.4f} | Accuracy: {metrics['accuracy']:.2%}")
    print(f"Đã lưu kết quả tại {RESULTS_DIR / 'evaluation'}")


if __name__ == "__main__":
    main()

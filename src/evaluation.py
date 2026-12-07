"""Единая оценка моделей на отложенных выборках."""
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, classification_report,
                             confusion_matrix, f1_score)
from .data import LABELS


def save_evaluation(name: str, texts, labels, predictions, probabilities=None,
                    elapsed_seconds=None, split="test", out_dir="reports"):
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    y = np.asarray(labels, dtype=int)
    pred = np.asarray(predictions, dtype=int)
    result = {
        "model": name, "split": split, "n_samples": len(y),
        "macro_f1": float(f1_score(y, pred, labels=[0, 1, 2], average="macro",
                                   zero_division=0)),
        "accuracy": float(accuracy_score(y, pred)),
        "classification_report": classification_report(
            y, pred, labels=[0, 1, 2], target_names=list(LABELS.values()),
            zero_division=0, output_dict=True
        ),
        "total_inference_seconds": elapsed_seconds,
        "milliseconds_per_review": (
            1000 * elapsed_seconds / len(y)
            if elapsed_seconds is not None and len(y) else None
        ),
    }
    (out / f"{name}_{split}_metrics.json").write_text(
        json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    cm = confusion_matrix(y, pred, labels=[0, 1, 2])
    fig, ax = plt.subplots(figsize=(7, 5))
    im = ax.imshow(cm, cmap="Blues")
    fig.colorbar(im, ax=ax)
    for row in range(3):
        for col in range(3):
            ax.text(col, row, str(cm[row, col]), ha="center", va="center")
    ax.set_xticks(range(3), labels=list(LABELS.values()), rotation=20)
    ax.set_yticks(range(3), labels=list(LABELS.values()))
    ax.set_xlabel("Прогноз")
    ax.set_ylabel("Реальный класс")
    ax.set_title(f"{name}: confusion matrix ({split})")
    fig.tight_layout()
    fig.savefig(out / f"{name}_{split}_confusion.png", dpi=160)
    plt.close(fig)
    errors = pd.DataFrame({
        "text": list(texts), "true_label": y, "predicted_label": pred
    })
    if probabilities is not None:
        errors["confidence"] = np.asarray(probabilities).max(axis=1)
    errors = errors[errors.true_label != errors.predicted_label]
    errors.head(100).to_csv(out / f"{name}_{split}_errors.csv", index=False)
    return result

"""Дообучение русскоязычного BERT; запускать после src.data."""
import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from datasets import Dataset
from sklearn.metrics import f1_score
from transformers import (AutoModelForSequenceClassification, AutoTokenizer,
                          DataCollatorWithPadding, EarlyStoppingCallback,
                          Trainer, TrainingArguments)
from .data import LABELS
from .evaluation import save_evaluation


def run(model_id: str, epochs: int, lr: float, batch_size: int,
        max_length: int, seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    parts = {
        name: pd.read_csv(f"data/processed/{name}.csv")
        for name in ("train", "val", "test")
    }
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    data = {}
    for name, df in parts.items():
        ds = Dataset.from_pandas(df[["text", "label"]], preserve_index=False)
        data[name] = ds.map(
            lambda batch: tokenizer(batch["text"], max_length=max_length,
                                    truncation=True), batched=True
        )
    model = AutoModelForSequenceClassification.from_pretrained(
        model_id, num_labels=3,
        id2label={i: LABELS[i] for i in LABELS},
        label2id={name: i for i, name in LABELS.items()},
        ignore_mismatched_sizes=True
    )
    args = TrainingArguments(
        output_dir="models/checkpoints",
        num_train_epochs=epochs, learning_rate=lr,
        per_device_train_batch_size=batch_size,
        per_device_eval_batch_size=batch_size * 2,
        eval_strategy="epoch", save_strategy="epoch",
        load_best_model_at_end=True, metric_for_best_model="macro_f1",
        greater_is_better=True, save_total_limit=2,
        weight_decay=0.01, warmup_ratio=0.05,
        report_to="none", seed=seed, data_seed=seed,
        fp16=torch.cuda.is_available()
    )
    def metrics(p):
        return {"macro_f1": f1_score(p.label_ids, p.predictions.argmax(axis=-1),
                                     labels=[0, 1, 2], average="macro",
                                     zero_division=0)}
    trainer = Trainer(
        model=model, args=args, train_dataset=data["train"],
        eval_dataset=data["val"], processing_class=tokenizer,
        data_collator=DataCollatorWithPadding(tokenizer),
        compute_metrics=metrics,
        callbacks=[EarlyStoppingCallback(early_stopping_patience=2)],
    )
    start = time.perf_counter()
    trainer.train()
    train_seconds = time.perf_counter() - start
    path = Path("models/bert")
    path.mkdir(parents=True, exist_ok=True)
    trainer.save_model(path)
    tokenizer.save_pretrained(path)
    Path("reports").mkdir(exist_ok=True)
    (Path("reports") / "bert_training.json").write_text(
        json.dumps({"model": model_id, "train_seconds": train_seconds,
                    "lr": lr, "epochs": epochs, "batch_size": batch_size,
                    "max_length": max_length, "seed": seed,
                    "training_log": trainer.state.log_history},
                   indent=2, ensure_ascii=False), encoding="utf-8")
    # Валидируем и тестируем уже выбранную по val модель.
    for name in ("val", "test"):
        start = time.perf_counter()
        output = trainer.predict(data[name])
        elapsed = time.perf_counter() - start
        scores = torch.softmax(torch.as_tensor(output.predictions), dim=1).numpy()
        result = save_evaluation(
            "bert", parts[name].text, parts[name].label, scores.argmax(axis=1),
            scores, elapsed_seconds=elapsed, split=name
        )
        print(f"{name} macro-F1: {result['macro_f1']:.4f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="cointegrated/rubert-tiny2")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--max-length", type=int, default=128)
    parser.add_argument("--seed", type=int, default=42)
    a = parser.parse_args()
    run(a.model, a.epochs, a.lr, a.batch_size, a.max_length, a.seed)

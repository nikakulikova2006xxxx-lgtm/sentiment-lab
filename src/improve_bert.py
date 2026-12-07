"""Серия корректных экспериментов с BERT: отбор по val, test только для победителя.

Использование:
 python -m src.improve_bert --models cointegrated/rubert-tiny2
 python -m src.improve_bert --models cointegrated/rubert-tiny2 DeepPavlov/rubert-base-cased
"""
import argparse
import gc
import json
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from datasets import Dataset
from sklearn.metrics import f1_score
from transformers import (AutoTokenizer, AutoModelForSequenceClassification,
    DataCollatorWithPadding, EarlyStoppingCallback, Trainer, TrainingArguments)
from .data import LABELS
from .evaluation import save_evaluation

def run(models, epochs, batch_size, seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    frames = {name: pd.read_csv(f"data/processed/{name}.csv")
              for name in ("train", "val", "test")}
    Path("reports").mkdir(exist_ok=True)
    Path("models").mkdir(exist_ok=True)
    candidates = []
    best_f1 = -1
    best_path = Path("models/bert_v2")
    # Сначала только validation, без просмотра тестовых ответов.
    for model_name in models:
        for max_length, lr in [(128, 2e-5), (256, 3e-5)]:
            run_id = f"{model_name.replace('/', '_')}_{max_length}_{lr}"
            print("Experiment:", run_id, flush=True)
            tokenizer = AutoTokenizer.from_pretrained(model_name)
            datasets = {}
            for split in ("train", "val"):
                ds = Dataset.from_pandas(frames[split][["text", "label"]],
                                        preserve_index=False)
                datasets[split] = ds.map(
                    lambda b: tokenizer(b["text"], truncation=True,
                                        max_length=max_length), batched=True)
            model = AutoModelForSequenceClassification.from_pretrained(
                model_name, num_labels=3, ignore_mismatched_sizes=True,
                id2label=LABELS,
                label2id={name: i for i, name in LABELS.items()})
            args = TrainingArguments(
                output_dir=f"models/experiments/{run_id}",
                num_train_epochs=epochs, learning_rate=lr,
                per_device_train_batch_size=batch_size,
                per_device_eval_batch_size=batch_size * 2,
                gradient_accumulation_steps=1,
                eval_strategy="epoch", save_strategy="epoch",
                load_best_model_at_end=True,
                metric_for_best_model="macro_f1",
                greater_is_better=True, save_total_limit=1,
                weight_decay=0.01, warmup_ratio=0.06,
                report_to="none", seed=seed, data_seed=seed,
                fp16=torch.cuda.is_available(),
            )
            def metrics(pred):
                return {"macro_f1": f1_score(
                    pred.label_ids, pred.predictions.argmax(axis=-1),
                    labels=[0, 1, 2], average="macro", zero_division=0)}
            trainer = Trainer(
                model=model, args=args, train_dataset=datasets["train"],
                eval_dataset=datasets["val"],
                processing_class=tokenizer,
                data_collator=DataCollatorWithPadding(tokenizer),
                compute_metrics=metrics,
                callbacks=[EarlyStoppingCallback(early_stopping_patience=2)],
            )
            start = time.perf_counter()
            trainer.train()
            seconds = time.perf_counter() - start
            val = trainer.evaluate()
            score = float(val["eval_macro_f1"])
            candidates.append({"run": run_id, "model": model_name,
                "max_length": max_length, "learning_rate": lr,
                "validation_macro_f1": score, "train_seconds": seconds})
            print("VAL macro-F1:", score, flush=True)
            if score > best_f1:
                best_f1 = score
                trainer.save_model(best_path)
                tokenizer.save_pretrained(best_path)
                (best_path / "training_config.json").write_text(json.dumps({
                    "max_length": max_length, "source_model": model_name,
                    "learning_rate": lr, "seed": seed, "epochs_max": epochs,
                }, indent=2), encoding="utf-8")
            del trainer, model, tokenizer, datasets
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    # Отложенный test: один раз, только для лучшего кандидата.
    tokenizer = AutoTokenizer.from_pretrained(best_path)
    winner = AutoModelForSequenceClassification.from_pretrained(best_path)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    winner.to(device).eval()
    max_length = json.loads((best_path / "training_config.json")
                            .read_text())["max_length"]
    texts = frames["test"].text.tolist()
    labels = frames["test"].label.tolist()
    probs = []
    start = time.perf_counter()
    for pos in range(0, len(texts), batch_size * 2):
        tokens = tokenizer(texts[pos:pos + batch_size * 2],
                           padding=True, truncation=True,
                           max_length=max_length,
                           return_tensors="pt").to(device)
        with torch.inference_mode():
            probs.extend(winner(**tokens).logits.softmax(-1).cpu().numpy())
    elapsed = time.perf_counter() - start
    probs = np.asarray(probs)
    result = save_evaluation("bert_v2", texts, labels, probs.argmax(axis=1),
                             probs, elapsed_seconds=elapsed, split="test")
    output = {"selection_split": "val", "candidates": candidates,
              "winning_validation_macro_f1": best_f1,
              "test_macro_f1": result["macro_f1"],
              "test_accuracy": result["accuracy"],
              "test_evaluated_once": True}
    Path("reports/bert_v2_experiments.json").write_text(
        json.dumps(output, indent=2, ensure_ascii=False), encoding="utf-8")
    print("Winner:", max(candidates, key=lambda x:x["validation_macro_f1"]))
    print("TEST macro-F1:", result["macro_f1"])

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--models", nargs="+", default=["cointegrated/rubert-tiny2"])
    p.add_argument("--epochs", type=int, default=5)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--seed", type=int, default=42)
    a = p.parse_args()
    run(a.models, a.epochs, a.batch_size, a.seed)

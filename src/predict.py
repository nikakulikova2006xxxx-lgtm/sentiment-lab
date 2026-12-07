"""Предсказания четырёх обученных моделей (v1 и v2)."""
import json
from pathlib import Path
import numpy as np


def available_models():
    choices = []
    for label, file in [
        ("TF-IDF + Logistic Regression", "models/baseline.joblib"),
        ("TF-IDF word+char (v2)", "models/baseline_v2.joblib"),
        ("RuBERT (дообученный)", "models/bert/config.json"),
        ("RuBERT улучшенный (v2)", "models/bert_v2/config.json"),
    ]:
        if Path(file).exists():
            choices.append(label)
    return choices


def load_predictor(name):
    if name in ("TF-IDF + Logistic Regression", "TF-IDF word+char (v2)"):
        import joblib
        path = ("models/baseline_v2.joblib" if "(v2)" in name
                else "models/baseline.joblib")
        model = joblib.load(path)
        def predict(texts):
            if hasattr(model, "predict_proba"):
                return model.predict_proba(texts)
            # У LinearSVC нет калиброванных вероятностей.
            # Softmax по decision_function используется ТОЛЬКО как
            # относительная оценка, НЕ как доверительная вероятность.
            scores = np.asarray(model.decision_function(texts))
            scores -= scores.max(axis=1, keepdims=True)
            probs = np.exp(scores)
            return probs / probs.sum(axis=1, keepdims=True)
        return predict
    if name in ("RuBERT (дообученный)", "RuBERT улучшенный (v2)"):
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
        path = Path("models/bert_v2" if "(v2)" in name else "models/bert")
        tokenizer = AutoTokenizer.from_pretrained(path)
        model = AutoModelForSequenceClassification.from_pretrained(path)
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model.to(device).eval()
        metadata = path / "training_config.json"
        max_length = (json.loads(metadata.read_text(encoding="utf-8"))
                      .get("max_length", 128) if metadata.exists() else 128)
        def predict(texts):
            results = []
            for start in range(0, len(texts), 16):
                batch = tokenizer(texts[start:start + 16], truncation=True,
                                  padding=True, max_length=max_length,
                                  return_tensors="pt").to(device)
                with torch.inference_mode():
                    scores = model(**batch).logits.softmax(dim=1).cpu().numpy()
                results.extend(scores)
            return np.asarray(results).reshape(-1, 3)
        return predict
    raise ValueError(f"Модель недоступна: {name}")

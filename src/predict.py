"""Прогноз с TF-IDF или локально дообученной BERT."""
from pathlib import Path
import numpy as np
from .data import LABELS


def available_models():
    choices = []
    if Path("models/baseline.joblib").exists():
        choices.append("TF-IDF + Logistic Regression")
    if (Path("models/bert/config.json")).exists():
        choices.append("RuBERT (дообученный)")
    return choices


def load_predictor(name):
    if name == "TF-IDF + Logistic Regression":
        import joblib
        model = joblib.load("models/baseline.joblib")
        def predict(texts):
            return model.predict_proba(texts)
        return predict
    if name == "RuBERT (дообученный)":
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
        tok = AutoTokenizer.from_pretrained("models/bert")
        model = AutoModelForSequenceClassification.from_pretrained("models/bert")
        model.eval()
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model.to(device)
        def predict(texts):
            result = []
            for start in range(0, len(texts), 16):
                batch = tok(texts[start:start + 16], truncation=True, padding=True,
                            max_length=128, return_tensors="pt").to(device)
                with torch.inference_mode():
                    scores = model(**batch).logits.softmax(dim=1).cpu().numpy()
                result.extend(scores)
            return np.asarray(result).reshape(-1, 3)
        return predict
    raise ValueError(f"Модель недоступна: {name}")

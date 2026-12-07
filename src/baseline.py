"""TF-IDF + логистическая регрессия: воспроизводимый baseline."""
import json
import time
from pathlib import Path

import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from .evaluation import save_evaluation


def run() -> None:
    root = Path("data/processed")
    train = pd.read_csv(root / "train.csv")
    val = pd.read_csv(root / "val.csv")
    test = pd.read_csv(root / "test.csv")
    model = Pipeline([
        ("tfidf", TfidfVectorizer(ngram_range=(1, 2), min_df=2,
                                   max_features=120000, sublinear_tf=True)),
        ("classifier", LogisticRegression(max_iter=1000, class_weight="balanced",
                                          random_state=42)),
    ])
    print("Обучаем TF-IDF + Logistic Regression...")
    start = time.perf_counter()
    model.fit(train.text, train.label)
    training_seconds = time.perf_counter() - start
    Path("models").mkdir(exist_ok=True)
    joblib.dump(model, "models/baseline.joblib")
    for name, part in [("val", val), ("test", test)]:
        start = time.perf_counter()
        predictions = model.predict(part.text)
        proba = model.predict_proba(part.text)
        elapsed = time.perf_counter() - start
        result = save_evaluation("baseline", part.text, part.label, predictions,
                                 proba, elapsed_seconds=elapsed, split=name)
        print(f"{name} macro-F1: {result['macro_f1']:.4f}")
    Path("reports/baseline_training.json").write_text(
        json.dumps({"training_seconds": training_seconds}, indent=2))


if __name__ == "__main__":
    run()

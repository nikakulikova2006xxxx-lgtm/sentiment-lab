"""Улучшенная классическая модель: слово + символьные n-граммы.

Выбор между кандидатами строго по validation; test используется один раз
после выбора победителя. Не сравнивайте с экспериментом №1 как будто
использовалась та же выборка: experiment №2 использует больше данных.
"""
import json
import time
from pathlib import Path
import joblib
import pandas as pd
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from .evaluation import save_evaluation

def build_model(kind):
    features = FeatureUnion([
        ("word", TfidfVectorizer(ngram_range=(1, 2), min_df=2,
                                  max_features=120000, sublinear_tf=True)),
        ("char", TfidfVectorizer(analyzer="char", ngram_range=(3, 5),
                                  min_df=3, max_features=180000,
                                  sublinear_tf=True)),
    ])
    if kind == "svm":
        classifier = LinearSVC(C=1.0, class_weight="balanced", random_state=42)
    elif kind == "logreg":
        classifier = LogisticRegression(C=3.0, max_iter=1200,
                                        class_weight="balanced", random_state=42)
    else:
        raise ValueError(kind)
    return Pipeline([("tfidf", features), ("classifier", classifier)])

def run():
    data = {n: pd.read_csv(f"data/processed/{n}.csv")
            for n in ("train", "val", "test")}
    Path("reports").mkdir(exist_ok=True)
    Path("models").mkdir(exist_ok=True)
    logs = []
    best = None
    for kind in ("svm", "logreg"):
        t = time.perf_counter()
        model = build_model(kind)
        model.fit(data["train"].text, data["train"].label)
        seconds = time.perf_counter() - t
        pred = model.predict(data["val"].text)
        f1 = f1_score(data["val"].label, pred,
                      average="macro", labels=[0, 1, 2], zero_division=0)
        logs.append({"kind": kind, "val_macro_f1": float(f1),
                     "train_seconds": seconds})
        print(kind, "validation macro-F1", round(f1, 4))
        if best is None or f1 > best[0]:
            best = (f1, kind, model)
    _, kind, model = best
    joblib.dump(model, "models/baseline_v2.joblib")
    # Только победитель проверяется на test.
    start = time.perf_counter()
    test = data["test"]
    pred = model.predict(test.text)
    elapsed = time.perf_counter() - start
    result = save_evaluation("baseline_v2", test.text, test.label,
                             pred, elapsed_seconds=elapsed, split="test")
    output = {"selection_split": "val", "selected": kind,
              "candidates": logs, "test_macro_f1": result["macro_f1"]}
    Path("reports/baseline_v2_experiments.json").write_text(
        json.dumps(output, indent=2, ensure_ascii=False), encoding="utf-8")
    print("Selected:", kind, "test macro-F1:", result["macro_f1"])

if __name__ == "__main__":
    run()

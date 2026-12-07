"""Скачивание открытого RuReviews, очистка, split и EDA."""
import argparse
import json
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.model_selection import train_test_split

DATASET = "mteb/RuReviewsClassification"
LABELS = {0: "Отрицательный", 1: "Нейтральный", 2: "Положительный"}
PROCESSED = Path("data/processed")
REPORTS = Path("reports")


def normalize_text(value: object) -> str:
    """Сохраняет эмоции и пунктуацию, убирает URL, HTML и лишние пробелы."""
    if not isinstance(value, str):
        return ""
    text = re.sub(r"<[^>]*>", " ", value)
    text = re.sub(r"https?://\\S+|www\\.\\S+", " ", text)
    return re.sub(r"\\s+", " ", text).strip()


def clean_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """Проверяет метки, нормализует тексты, удаляет противоречивые дубли."""
    if not {"text", "label"}.issubset(df.columns):
        raise ValueError("Датасет должен иметь колонки text и label")
    out = df[["text", "label"]].copy()
    out["text"] = out["text"].map(normalize_text)
    out["label"] = pd.to_numeric(out["label"], errors="coerce")
    out = out[(out.text.str.len() >= 3) & out.label.isin(LABELS)].copy()
    out["label"] = out["label"].astype(int)
    out["key"] = out["text"].str.casefold()
    # Если одинаковый текст имеет разные классы, он исключается целиком.
    disagreements = out.groupby("key")["label"].transform("nunique").gt(1)
    out = out.loc[~disagreements].drop_duplicates(subset="key")
    return out[["text", "label"]].reset_index(drop=True)


def split_dataframe(df: pd.DataFrame, seed: int = 42):
    """Стратифицированные 70/15/15, без пересекающихся текстов."""
    train, other = train_test_split(
        df, test_size=0.30, random_state=seed, stratify=df.label
    )
    val, test = train_test_split(
        other, test_size=0.5, random_state=seed, stratify=other.label
    )
    return train.reset_index(drop=True), val.reset_index(drop=True), test.reset_index(drop=True)


def run(per_class: int = 5000) -> None:
    from datasets import load_dataset

    print(f"Загружаем {DATASET}...")
    dataset = load_dataset(DATASET)
    # Берём исходный train, а не переданный разработчиками holdout test.
    df = clean_dataframe(dataset["train"].to_pandas())
    if per_class > 0:
        df = (df.groupby("label", group_keys=False)
              .apply(lambda x: x.sample(n=min(len(x), per_class), random_state=42),
                     include_groups=False)
              .reset_index(drop=True))
    train, val, test = split_dataframe(df)
    PROCESSED.mkdir(parents=True, exist_ok=True)
    REPORTS.mkdir(parents=True, exist_ok=True)
    for name, part in [("train", train), ("val", val), ("test", test)]:
        part.to_csv(PROCESSED / f"{name}.csv", index=False, encoding="utf-8-sig")
    summary = {
        "dataset": DATASET, "seed": 42, "per_class_limit": per_class,
        "total": len(df),
        "splits": {
            name: {"rows": len(part),
                   "labels": {LABELS[k]: int(v) for k, v in
                              part.label.value_counts().sort_index().items()}}
            for name, part in [("train", train), ("val", val), ("test", test)]
        },
        "length_mean": float(df.text.str.len().mean()),
    }
    (REPORTS / "data_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    df.label.map(LABELS).value_counts().reindex(list(LABELS.values())).plot.bar(
        rot=0, title="Распределение отзывов по классам"
    )
    plt.tight_layout()
    plt.savefig(REPORTS / "class_distribution.png", dpi=160)
    plt.close()
    df.assign(length=df.text.str.len()).boxplot(column="length", by="label")
    plt.suptitle("")
    plt.title("Длина отзывов по классам (символы)")
    plt.xlabel("0 — отриц.; 1 — нейтр.; 2 — полож.")
    plt.tight_layout()
    plt.savefig(REPORTS / "text_lengths.png", dpi=160)
    plt.close()
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--per-class", type=int, default=5000,
                        help="0 = без ограничения, иначе максимум на класс")
    run(parser.parse_args().per_class)

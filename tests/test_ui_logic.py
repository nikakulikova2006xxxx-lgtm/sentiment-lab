"""Проверки пакетного анализа и загрузки CSV без реальных весов."""
import numpy as np
import pandas as pd
import pytest
from src.ui_logic import analyze_batch, read_csv, validate_scores


def fake_predict(texts):
    return np.tile([[0.10, 0.20, 0.70]], (len(texts), 1))


def test_batch_preserves_columns_and_empty_rows():
    original = pd.DataFrame({
        "id": [10, 11, 12], "text": ["Хорошо", "", None]
    })
    result = analyze_batch(original, fake_predict)
    assert list(result.id) == [10, 11, 12]
    assert list(result.sentiment) == ["Положительный", "Нет текста", "Нет текста"]
    assert result.loc[0, "positive_score"] == pytest.approx(0.7)
    assert np.isnan(result.loc[1, "score"])


def test_empty_csv_and_missing_text():
    with pytest.raises(ValueError, match="text"):
        read_csv(b"review\nhello\n")
    with pytest.raises(ValueError, match="не содержит отзывов"):
        analyze_batch(pd.DataFrame({"text": []}), fake_predict)


def test_utf8_csv():
    result = read_csv("text\nХороший товар\n".encode("utf-8-sig"))
    assert result.text.iloc[0] == "Хороший товар"


def test_invalid_scores():
    with pytest.raises(ValueError):
        validate_scores([[0.5, 0.5]], 1)
    with pytest.raises(ValueError):
        validate_scores([[0.5, float("nan"), 0.5]], 1)


def test_batch_limit():
    with pytest.raises(ValueError, match="Максимум"):
        analyze_batch(pd.DataFrame({"text": ["отзыв"] * 10001}), fake_predict)

import pandas as pd
import pytest
from src.data import clean_dataframe, normalize_text, split_dataframe


def test_normalization():
    assert normalize_text(" <b>Товар</b>   супер! https://ex.com ") == "Товар супер!"
    assert normalize_text(None) == ""


def test_clean_removes_duplicates_and_conflicts():
    df = pd.DataFrame({
        "text": ["Очень хорошо", "очень хорошо", "Плохо", "плохо",
                 "Так себе", "Отлично", ""],
        "label": [2, 2, 0, 2, 1, 2, 0],
    })
    cleaned = clean_dataframe(df)
    assert cleaned.text.tolist() == ["Очень хорошо", "Так себе", "Отлично"]


def test_split_no_leakage():
    df = pd.DataFrame([
        {"text": f"Уникальный отзыв номер {i} класса {label}", "label": label}
        for label in range(3) for i in range(30)
    ])
    tr, val, te = split_dataframe(df)
    assert len(tr) + len(val) + len(te) == len(df)
    sets = [set(d.text) for d in (tr, val, te)]
    assert not (sets[0] & sets[1] or sets[0] & sets[2] or sets[1] & sets[2])
    assert all(set(part.label) == {0, 1, 2} for part in (tr, val, te))


def test_wrong_columns():
    with pytest.raises(ValueError):
        clean_dataframe(pd.DataFrame({"review": ["ok"]}))

"""Чистые функции для интерфейса SentimentLab (без зависимости от Streamlit)."""
import io
import numpy as np
import pandas as pd

LABEL_NAMES = ["Отрицательный", "Нейтральный", "Положительный"]
MAX_BATCH = 10000
MAX_FILE_BYTES = 8 * 1024 * 1024


def validate_scores(scores, n):
    """Проверка формы выхода модели, без изменения исходных вероятностей."""
    scores = np.asarray(scores, dtype=float)
    if scores.shape != (n, 3):
        raise ValueError(f"Модель вернула {scores.shape}, ожидалось ({n}, 3)")
    if not np.isfinite(scores).all():
        raise ValueError("Модель вернула некорректные значения")
    return scores


def analyze_batch(frame, predictor):
    """Обрабатывает только непустые строки и сохраняет исходные столбцы."""
    if "text" not in frame.columns:
        raise ValueError("Требуется колонка text")
    if len(frame) == 0:
        raise ValueError("Файл не содержит отзывов")
    if len(frame) > MAX_BATCH:
        raise ValueError(f"Максимум {MAX_BATCH:,} строк за раз")
    out = frame.copy().reset_index(drop=True)
    mask = out["text"].notna() & out["text"].astype(str).str.strip().ne("")
    out["sentiment"] = "Нет текста"
    out["score"] = float("nan")
    out["negative_score"] = float("nan")
    out["neutral_score"] = float("nan")
    out["positive_score"] = float("nan")
    if mask.any():
        texts = out.loc[mask, "text"].astype(str).tolist()
        scores = validate_scores(predictor(texts), len(texts))
        out.loc[mask, "sentiment"] = [LABEL_NAMES[i] for i in scores.argmax(axis=1)]
        out.loc[mask, "score"] = scores.max(axis=1)
        for i, col in enumerate(("negative_score", "neutral_score", "positive_score")):
            out.loc[mask, col] = scores[:, i]
    return out


def read_csv(upload):
    """Ограниченный по размеру CSV UTF-8 / UTF-8-BOM."""
    raw = upload.getvalue() if hasattr(upload, "getvalue") else upload
    if len(raw) > MAX_FILE_BYTES:
        raise ValueError("CSV превышает 8 МБ")
    try:
        frame = pd.read_csv(io.BytesIO(raw), encoding="utf-8-sig")
    except (UnicodeDecodeError, pd.errors.ParserError) as error:
        raise ValueError("Не удалось прочитать CSV. Сохраните файл в UTF-8.") from error
    if "text" not in frame.columns:
        raise ValueError("Добавьте колонку text с текстами отзывов")
    return frame

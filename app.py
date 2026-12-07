"""SentimentLab: Streamlit-демонстрация."""
import io
import time
import pandas as pd
import streamlit as st
from src.data import LABELS
from src.predict import available_models, load_predictor

st.set_page_config(page_title="SentimentLab", page_icon="🧠", layout="wide")
st.title("🧠 SentimentLab")
st.caption("Анализ тональности русскоязычных отзывов · открытые данные RuReviews")
choices = available_models()
if not choices:
    st.warning("Обученная модель пока отсутствует. Выполните: python -m src.data, затем python -m src.baseline")
    st.code("python -m src.data --per-class 5000\npython -m src.baseline", language="bash")
    st.stop()
selected = st.selectbox("Модель", choices, index=len(choices) - 1)


@st.cache_resource(show_spinner="Загружаем модель...")
def get_model(model_name):
    return load_predictor(model_name)


predict = get_model(selected)
one, many = st.tabs(["Один отзыв", "CSV с отзывами"])
with one:
    text = st.text_area("Текст отзыва", "Отличный товар, доставили быстро!", height=140)
    if st.button("Проанализировать", type="primary"):
        if not text.strip():
            st.error("Введите текст отзыва.")
        else:
            t = time.perf_counter()
            scores = predict([text])[0]
            elapsed = (time.perf_counter() - t) * 1000
            label = int(scores.argmax())
            st.subheader(LABELS[label])
            st.metric("Уверенность (оценка вероятности)", f"{scores[label]:.1%}")
            st.caption(f"Время запроса: {elapsed:.1f} мс")
            for idx, score in enumerate(scores):
                st.write(f"{LABELS[idx]}: {score:.1%}")
                st.progress(float(score))
with many:
    upload = st.file_uploader("Загрузите UTF-8 CSV с колонкой text", type="csv")
    if upload is not None:
        try:
            df = pd.read_csv(upload)
            if "text" not in df.columns:
                st.error("В CSV отсутствует колонка text.")
            elif len(df) == 0:
                st.warning("CSV не содержит строк.")
            elif len(df) > 10000:
                st.error("За один запуск можно обработать максимум 10 000 строк.")
            else:
                df = df.copy()
                valid = df["text"].notna() & df["text"].astype(str).str.strip().ne("")
                df["sentiment"] = "Нет текста"
                df["confidence"] = float("nan")
                if valid.any():
                    scores = predict(df.loc[valid, "text"].astype(str).tolist())
                    df.loc[valid, "sentiment"] = [LABELS[int(i)] for i in scores.argmax(axis=1)]
                    df.loc[valid, "confidence"] = scores.max(axis=1)
                st.dataframe(df.head(200), use_container_width=True)
                st.bar_chart(df["sentiment"].value_counts())
                st.download_button("Скачать результаты CSV",
                    df.to_csv(index=False).encode("utf-8-sig"),
                    file_name="sentiment_results.csv", mime="text/csv")
        except (UnicodeDecodeError, pd.errors.ParserError) as exc:
            st.error(f"Ошибка чтения CSV: {exc}")
st.divider()
st.caption("Модель может ошибаться. Уверенность не означает вероятность корректного решения.")

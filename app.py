"""SentimentLab — приложение для анализа русскоязычных отзывов."""
from pathlib import Path
import time

import pandas as pd
import streamlit as st

from src.predict import available_models, load_predictor
from src.ui_logic import LABEL_NAMES, analyze_batch, read_csv, validate_scores

st.set_page_config(
    page_title="SentimentLab | Анализ отзывов",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Встроенные стили не требуют отдельного фронтенд-сборщика.
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Manrope:wght@400;500;600;700;800&display=swap');
html,body,[class*="css"],[data-testid="stApp"] {font-family:'Manrope',sans-serif;}
[data-testid="stApp"] {background:linear-gradient(145deg,#f6f9ff 0%,#f9fbfe 50%,#f5f7fb 100%);color:#15233d;}
[data-testid="stSidebar"] {background:#0d1832;}
[data-testid="stSidebar"] * {color:#eef3ff !important;}
[data-testid="stSidebar"] [data-baseweb="select"] * {color:#0d1832 !important;}
.block-container {max-width:1280px;padding-top:1.55rem;padding-bottom:3rem;}
.hero {padding:28px 32px;border-radius:22px;background:linear-gradient(120deg,#10264f,#1a4385 66%,#2562b7);color:white;margin-bottom:22px;box-shadow:0 12px 30px #1c3e831c;}
.eyebrow {color:#a7d6ff;font-size:.73rem;text-transform:uppercase;letter-spacing:2px;font-weight:800;}
.hero h1 {font-size:2.45rem;font-weight:800;letter-spacing:-.06rem;margin:.5rem 0;}
.hero p {color:#deebff;font-size:1.02rem;max-width:680px;margin:0;}
.metricbox {background:white;border:1px solid #e6ecf5;border-radius:16px;padding:20px;box-shadow:0 6px 19px #1f36750a;min-height:116px;}
.metricbox .small {font-size:.77rem;font-weight:700;color:#667795;text-transform:uppercase;letter-spacing:.04em;}
.metricbox .big {font-size:1.7rem;font-weight:800;color:#162c54;padding-top:7px;}
.metricbox .sub {font-size:.76rem;color:#8090a9;}
.section {font-size:1.12rem;font-weight:800;color:#12294e;margin:20px 0 10px;}
.result {border-radius:18px;border:1px solid #dfe8f6;padding:22px;background:white;margin:10px 0 18px;}
.result .headline {font-size:1.55rem;font-weight:800;}
.result .meta {font-size:.85rem;color:#7786a1;margin-top:8px;}
.note {border-left:3px solid #3a78c8;padding:12px 15px;background:#eef5ff;border-radius:0 9px 9px 0;font-size:.87rem;color:#456081;}
.footer {color:#7a8ba5;font-size:.78rem;text-align:center;padding-top:30px;}
</style>
""", unsafe_allow_html=True)

def metric_card(title, value, note=""):
    st.markdown(
        f'<div class="metricbox"><div class="small">{title}</div>'
        f'<div class="big">{value}</div><div class="sub">{note}</div></div>',
        unsafe_allow_html=True,
    )


@st.cache_resource(show_spinner="Загружаем обученную модель…")
def get_predictor(name):
    return load_predictor(name)


def show_scores(scores):
    colors = ["#db6670", "#d9a64c", "#259980"]
    for i, label in enumerate(LABEL_NAMES):
        a, b = st.columns([1.2, 4], gap="medium")
        with a:
            st.write(f"**{label}**  ·  {scores[i]:.1%}")
        with b:
            st.progress(float(min(max(scores[i], 0), 1)))


def page_title(title, detail):
    st.markdown(f'<div class="section">{title}</div>', unsafe_allow_html=True)
    st.caption(detail)


st.markdown(
    '<div class="hero"><div class="eyebrow">NLP · ОТКРЫТЫЕ ДАННЫЕ · МАШИННОЕ ОБУЧЕНИЕ</div>'
    '<h1>SentimentLab <span style="font-size:1.3rem">✦</span></h1>'
    '<p>Интеллектуальный анализ тональности русскоязычных отзывов: '
    'от отдельных сообщений до тысяч записей в одном файле.</p></div>',
    unsafe_allow_html=True,
)

with st.sidebar:
    st.markdown("## 🧠 SentimentLab")
    st.caption("Панель анализа")
    st.divider()
    choices = available_models()
    preferred = "RuBERT улучшенный (v2)"
    index = choices.index(preferred) if preferred in choices else (len(choices)-1 if choices else 0)
    if choices:
        selected = st.selectbox("Активная модель", choices, index=index)
    else:
        selected = None
    if st.session_state.get("_previous_model") != selected:
        st.session_state.pop("last_result", None)
        st.session_state.pop("batch_result", None)
        st.session_state["_previous_model"] = selected
    st.divider()
    st.markdown("**Результаты исследования**")
    st.metric("Macro-F1 (RuBERT v2)", "0,7610")
    st.caption("Тестовая выборка эксперимента №2; это не вероятность правильности отдельного прогноза.")
    st.markdown("**Данные**")
    st.caption("RuReviews · 3 класса · русский язык")
    st.divider()
    st.markdown("[Исходный код на GitHub](https://github.com/nikakulikova2006xxxx-lgtm/sentiment-lab)")
    st.caption("Учебный проект · 2026")

cols = st.columns(3, gap="medium")
with cols[0]:
    metric_card("Модель", "RuBERT v2", "Дообученный трансформер")
with cols[1]:
    metric_card("Macro-F1", "0,7610", "Подтверждённое качество на test")
with cols[2]:
    metric_card("Категории", "3", "Негатив · Нейтрально · Позитив")

if selected is None:
    st.warning("Обученные модели не найдены. Установите архив с весами перед запуском анализа.")
    st.code(
        "python install_models.py sentimentlab-v2-inference.zip\n"
        "python -m streamlit run app.py", language="bash"
    )
    st.info("Инструкция находится в README репозитория. Для просмотра оформления модели не требуются.")
    st.stop()

try:
    predictor = get_predictor(selected)
except (OSError, ValueError, ImportError) as error:
    st.error(f"Модель не удалось загрузить: {error}")
    st.stop()

single, batch, about = st.tabs(["✍️ Анализ отзыва", "📁 Анализ CSV", "📊 О проекте"])

with single:
    left, right = st.columns([1.15, 1], gap="large")
    with left:
        page_title("Проверить тональность", "Введите отзыв или выберите демонстрационный пример.")
        samples = {
            "Свой текст": "",
            "Положительный пример": "Очень понравилось качество! Удобно, красиво и доставили быстро.",
            "Нейтральный пример": "Заказ приехал в среду, упаковка стандартная, цвет соответствует фотографии.",
            "Отрицательный пример": "Ужасное качество, товар порвался после первого использования.",
        }
        example = st.selectbox("Примеры отзывов", list(samples), key="example_choice")
        if "review_text" not in st.session_state:
            st.session_state.review_text = samples["Положительный пример"]
        def use_example():
            st.session_state.review_text = samples[st.session_state.example_choice]
        # Callback выполняется до создания text_area в следующем rerun.
        st.button("Подставить выбранный пример", on_click=use_example,
                  use_container_width=True)
        review = st.text_area("Текст отзыва", key="review_text", height=190,
                              max_chars=5000, placeholder="Например: Товар хороший, но доставка задержалась…")
        analyze = st.button("🔍 Проанализировать отзыв", type="primary",
                            use_container_width=True)
    with right:
        page_title("Результат классификации", "Тональность и распределение оценок по классам.")
        if analyze:
            if not review.strip():
                st.warning("Сначала введите непустой текст.")
            else:
                start = time.perf_counter()
                try:
                    scores = validate_scores(predictor([review]), 1)[0]
                    elapsed = (time.perf_counter() - start) * 1000
                    winner = int(scores.argmax())
                    color = ["#b94756", "#ad7b21", "#167b63"][winner]
                    emoji = ["😞", "😐", "😊"][winner]
                    st.session_state.last_result = (scores, elapsed, winner, review)
                except (ValueError, RuntimeError, OSError) as exc:
                    st.error(f"Не удалось выполнить анализ: {exc}")
        stored = st.session_state.get("last_result")
        if stored:
            scores, elapsed, winner, original = stored
            st.markdown(
                f'<div class="result"><div class="eyebrow" style="color:#6b83a6">'
                f'ОПРЕДЕЛЁННАЯ ТОНАЛЬНОСТЬ</div><div class="headline" '
                f'style="color:{["#b94756", "#ad7b21", "#167b63"][winner]}">'
                f'{["😞", "😐", "😊"][winner]} {LABEL_NAMES[winner]}</div>'
                f'<div class="meta">Оценка класса: {scores[winner]:.1%}'
                f' · Время обработки: {elapsed:.0f} мс</div></div>',
                unsafe_allow_html=True,
            )
            show_scores(scores)
            st.caption("Показанный результат относится к последнему обработанному отзыву.")
        else:
            st.info("Здесь появится результат после нажатия «Проанализировать отзыв».")
        st.markdown(
            '<div class="note">Оценки классов не являются гарантированной вероятностью '
            'правильного ответа. Модель может ошибаться на сарказме и неоднозначных фразах.</div>',
            unsafe_allow_html=True,
        )

with batch:
    page_title("Массовый анализ отзывов", "Загрузите CSV: обязательная колонка text, до 10 000 строк и 8 МБ.")
    template = pd.DataFrame({"text": [
        "Отличный товар, всем рекомендую!",
        "Размер подошёл, доставили в четверг.",
        "Качество очень плохое, разочарована.",
    ]})
    a, b = st.columns([1, 1], gap="large")
    with a:
        st.download_button("⬇ Скачать пример CSV", template.to_csv(index=False).encode("utf-8-sig"),
                           "sentiment_example.csv", mime="text/csv", use_container_width=True)
        upload = st.file_uploader("Загрузите файл в UTF-8", type=["csv"])
        run_batch = st.button("⚡ Запустить пакетный анализ", type="primary",
                              disabled=upload is None, use_container_width=True)
    if run_batch and upload is not None:
        try:
            frame = read_csv(upload)
            start = time.perf_counter()
            with st.spinner("Классифицируем отзывы…"):
                result = analyze_batch(frame, predictor)
            st.session_state.batch_result = result
            st.session_state.batch_elapsed = time.perf_counter() - start
        except (ValueError, OSError, RuntimeError) as error:
            st.error(str(error))
    output = st.session_state.get("batch_result")
    if output is not None:
        valid = output[output.sentiment.isin(LABEL_NAMES)]
        c1, c2, c3 = st.columns(3)
        c1.metric("Всего строк", len(output))
        c2.metric("Проанализировано", len(valid))
        c3.metric("Время", f"{st.session_state.batch_elapsed:.2f} с")
        st.markdown('<div class="section">Распределение тональности</div>', unsafe_allow_html=True)
        st.bar_chart(valid.sentiment.value_counts().reindex(LABEL_NAMES, fill_value=0))
        st.dataframe(output, use_container_width=True, hide_index=True)
        st.download_button("⬇ Скачать результаты анализа", output.to_csv(index=False).encode("utf-8-sig"),
                           file_name="sentiment_predictions.csv", mime="text/csv",
                           type="primary", use_container_width=True)
        st.caption("Колонки negative_score, neutral_score и positive_score — оценки классов.")

with about:
    page_title("Как работает SentimentLab", "Полностью воспроизводимый учебный NLP-проект.")
    st.markdown("""
**1. Открытые данные.** Используется RuReviews — набор отзывов о товарах на русском языке.

**2. Подготовка.** Удаление дубликатов, нормализация текстов, стратифицированное разбиение.

**3. Обучение.** В проекте сравнивались TF-IDF + логистическая регрессия и RuBERT-tiny2.

**4. Оценка качества.** Основная метрика — **macro-F1**. Лучшее подтверждённое значение
во втором эксперименте: **0,7610** на отложенной тестовой выборке.

**5. Применение.** Одиночная классификация, пакетная обработка CSV и выгрузка данных.
""")
    st.info("Результаты зависят от предметной области. Модель обучена на отзывах о товарах и не является универсальным детектором эмоций.")
    st.markdown("[Посмотреть методику и код эксперимента →](https://github.com/nikakulikova2006xxxx-lgtm/sentiment-lab)")

st.markdown('<div class="footer">SentimentLab · Машинное обучение и открытые данные · 2026</div>',
            unsafe_allow_html=True)

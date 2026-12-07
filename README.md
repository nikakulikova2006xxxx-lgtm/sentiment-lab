# SentimentLab — анализ тональности русскоязычных отзывов

Учебный проект по технологии работы с открытыми данными. Полный процесс: **открытый источник → очистка → EDA → TF-IDF baseline → fine-tuning RuBERT → сравнение macro-F1 → веб-демо**.

## Данные и их происхождение

RuReviews (Smetanin & Komarov, 2019), русскоязычные отзывы о женской одежде и аксессуарах: [исходный датасет](https://github.com/sismetanin/rureviews), лицензия исходного репозитория Apache-2.0. Для загрузки используем [mteb/RuReviewsClassification](https://huggingface.co/datasets/mteb/RuReviewsClassification), также обозначенный как Apache-2.0. Классы: **0 — отрицательный, 1 — нейтральный, 2 — положительный**. Разметка автоматически получена из оценок: она может содержать ошибки; выводы относятся к предметной области исходных отзывов.

Датасет автоматически загружается во время подготовки; не включён в Git. Разделение train/validation/test происходит *после* удаления дубликатов, с фиксированным seed=42. Исходные готовые split не смешиваются с оценкой качества.

## Быстрый запуск

Рекомендуется **Python 3.11**.

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
python -m src.data --per-class 5000
python -m src.baseline
streamlit run app.py
```

Первый запуск загружает открытые данные. `--per-class 5000` — быстрый воспроизводимый эксперимент; `--per-class 0` — все доступные записи. Для полного эксперимента (включая GPU fine-tuning):

```bash
pip install -r requirements-bert.txt
python -m src.train_bert --epochs 3 --model cointegrated/rubert-tiny2
```

На бесплатном Google Colab откройте [ноутбук проекта](notebooks/colab_training.ipynb), выберите **Среда выполнения → Сменить среду выполнения → T4 GPU**, затем **Выполнить все**. Ноутбук сам скачивает репозиторий и сохраняет результаты; все значения F1 появляются только после выполнения.

### Отчёты и артефакты

- `data/processed/{train,val,test}.csv` — очищенные выборки, не публикуются в Git;
- `reports/data_summary.json`, `reports/class_distribution.png`, `reports/text_lengths.png` — EDA;
- `models/baseline.joblib` — классификатор TF-IDF + LogisticRegression;
- `models/bert/` — дообученная нейросеть;
- `reports/baseline_metrics.json`, `reports/bert_metrics.json` — реальные результаты;
- `reports/*_confusion.png`, `reports/*_errors.csv` — ошибки и матрицы;
- `app.py` — Streamlit: один текст или загрузка CSV.

**Важно:** цель `macro-F1 > 0.85` — гипотеза, а не гарантированный результат. Указанные метрики никогда не подставляются вручную. Отложенный тест используется один раз после выбора модели по validation.

## Методы

1. **Baseline**: TF-IDF (слова 1–2 граммы) + Logistic Regression, `class_weight=balanced`.
2. **Transformer**: `cointegrated/rubert-tiny2`, модель 29M параметров, дообучение в Hugging Face Transformers; оптимизируются cross-entropy, learning rate, эпохи.
3. **Оценка**: macro-F1, accuracy, precision/recall/F1 по классам, confusion matrix, примеры ошибок; разделение train/val/test и фиксированные random seed.
4. **Интерфейс**: отображение класса, вероятностей (у baseline это приближённые вероятности), CSV пакетный прогноз, экспорт.

## Структура

```text
app.py
src/
  data.py          # получение, очистка и EDA
  baseline.py      # обучение, оценка и артефакты TF-IDF
  train_bert.py    # fine-tuning и оценка RuBERT
  predict.py       # унифицированный интерфейс моделей
tests/              # автоматические проверки
notebooks/colab_training.ipynb
docs/DATA.md
docs/DEFENSE.md
.github/workflows/ci.yml
```

## Источники и ограничения

- [RuReviews original](https://github.com/sismetanin/rureviews)
- [RuReviewsClassification on Hugging Face](https://huggingface.co/datasets/mteb/RuReviewsClassification)
- [ruBERT-tiny2](https://huggingface.co/cointegrated/rubert-tiny2)
- Sergey Smetanin, Michail Komarov. *Sentiment Analysis of Product Reviews in Russian using Convolutional Neural Networks*, IEEE CBI 2019, DOI: 10.1109/CBI.2019.00062.

Модель не предназначена для критичных решений и может ошибаться на сарказме, коротких отзывах и других доменах. Данные и веса не публикуются автоматически.

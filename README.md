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


## Эксперимент №2 — повышение качества (подготовлен)

Первый эксперимент на 15 000 отзывов дал **0.740898 macro-F1 на test для RuBERT-tiny2** (см. [отчёт](reports/EXPERIMENT_01.md)). Это подтверждённая метрика, а не целевые 0.85.

Для улучшения предусмотрена отдельная конфигурация на *всех доступных данных* RuReviews:

1. `python -m src.data --per-class 0` — без ограничения 5000 отзывов на класс.
2. `python -m src.improve_baseline` — TF-IDF слов + символьные 3–5-граммы, SVM против Logistic Regression; победитель выбирается по validation.
3. `python -m src.improve_bert --models cointegrated/rubert-tiny2 --epochs 5` — две комбинации длины/скорости обучения, выбор по validation, test только для победителя.
4. Дополнительно сравнение с более крупной архитектурой: `python -m src.improve_bert --models cointegrated/rubert-tiny2 DeepPavlov/rubert-base-cased --epochs 5 --batch-size 8`. Выбирать заранее единый список кандидатов: нельзя решать, какой вариант запускать, исходя из промежуточного test.
5. [Готовый Colab-ноутбук эксперимента №2](notebooks/improvement_experiment.ipynb) содержит команды подготовки, обучения и экспорта отчётов/весов.

**Результаты эксперимента №2 ещё не измерены.** Смена объёма данных означает другую test-выборку: корректно сравнивать модели внутри нового эксперимента и на заранее зафиксированных одинаковых выборках.

**Автоматический быстрый эксперимент:** GitHub Actions `Baseline v2 experiment` загружает весь датасет и обучает два классических алгоритма без локальной установки; метрики прикладываются к запуску в разделе Artifacts. Трансформер требует GPU, поэтому запускается в Colab.

Важно: `LinearSVC` не выдаёт калиброванной вероятности; интерфейс показывает преобразованные относительные оценки, их нельзя интерпретировать как достоверную уверенность.

## Презентация

Расширенная презентация проекта содержит реальные метрики первого эксперимента, фрагменты кода `src/data.py`, `src/baseline.py`, `src/train_bert.py`, `src/improve_baseline.py` и четыре подписанных места под скриншоты GitHub/интерфейса. После получения результатов второго эксперимента обновите сравнительную таблицу без вымышленных значений.


## Запуск приложения с обученными весами второго эксперимента

Файл `sentimentlab-v2-inference.zip` содержит готовые модели, но намеренно **не коммитится в GitHub** (размер и условия распространения весов). Скопируйте ZIP в корень репозитория **не распаковывая**. Далее:

```bash
python -m pip install -r requirements-bert.txt
python -m pip install scikit-learn==1.6.1
python install_models.py sentimentlab-v2-inference.zip
python -m streamlit run app.py
```

Совместимость: модель `baseline_v2.joblib` была сохранена со scikit-learn **1.6.1**; безопаснее использовать ту же версию при загрузке. Сериализованные `.joblib` файлы доверяйте только себе или проверенному автору; при загрузке возможен запуск произвольного кода. `install_models.py` извлекает только заранее разрешённые пути и проверяет наличие ключевых файлов.

Для просмотра Streamlit используйте локальный адрес, который программа выведет в терминале (обычно `http://localhost:8501`). Выберите `RuBERT улучшенный (v2)` для нейросети или `TF-IDF word+char (v2)` для классики.

### Проверка сохранённых весов

В полученном архиве проверены основные файлы `bert_v2` и `baseline_v2`. Классическая модель была успешно загружена и выполнила тестовые предсказания. Это проверка инференса, не повторная оценка macro-F1. При испытании полного Streamlit-интерфейса на конкретном компьютере возможны отдельные проблемы с зависимостями.

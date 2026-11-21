# Извлечение упоминаний бренда и модели товаров из отзывов

Курсовая работа по дисциплине «Прикладные интеллектуальные системы» (БГУИР).
Цель проекта — автоматическое извлечение упоминаний бренда (brand) и модели (model) товара из русскоязычных отзывов на базе предобученной языковой модели семейства RuBERT (DeepPavlov/rubert-base-cased), сравнение со словарным бейзлайном, а также упаковка решения в виде REST API, веб-интерфейса и конфигурации контейнеризации.

## Архитектура проекта

- src/eda.py — разведочный анализ данных (EDA), статистика по брендам, моделям и длинам отзывов.
- src/dataset.py — подготовка датасета, разбиение на выборки (train, val, test) и токенизация.
- src/baseline.py — словарный бейзлайн (DictionaryBaseline) и оценка качества (evaluate_exact_match).
- src/train.py — обучение модели EncoderExtractor на базе DeepPavlov/rubert-base-cased и сохранение чекпоинта.
- src/evaluate.py — оценка на тестовой выборке, матрицы ошибок и разбор примеров предсказаний.
- src/api.py — REST API на FastAPI (/health, /predict, интерактивная документация /docs).
- src/app.py — веб-интерфейс на Streamlit для взаимодействия с FastAPI.
- Dockerfile, .dockerignore, docker-compose.yml — конфигурация контейнеризации сервисов.
- requirements.txt — зависимости проекта.

## Установка и локальный запуск

1. Создайте и активируйте виртуальное окружение в Windows PowerShell:
python -m venv .venv
.\.venv\Scripts\Activate.ps1

2. Установите зависимости:
python -m pip install --upgrade pip
pip install -r requirements.txt

3. Запустите REST API (FastAPI):
uvicorn src.api:app --host 127.0.0.1 --port 8000
Документация Swagger UI доступна по адресу: http://127.0.0.1:8000/docs

4. Запустите веб-интерфейс (Streamlit) в отдельном терминале при работающем API:
streamlit run src/app.py
Интерфейс открывается по адресу: http://localhost:8501

## Пример работы с API

Запрос POST /predict:
{
  "text": "Отличные наушники JBL, звук чистый, но айфон заряжает медленно"
}

Ответ (200 OK):
{
  "brand": "Unknown",
  "model": "Unknown",
  "brand_confidence": 0.9802,
  "model_confidence": 0.9591
}

## Контейнеризация (Docker)

В проекте подготовлены Dockerfile, .dockerignore и docker-compose.yml для запуска сервисов api (порт 8000) и web (порт 8501):
docker compose up --build
# Извлечение упоминаний бренда и модели товара из русскоязычных отзывов

Курсовой проект по дисциплине «Прикладные интеллектуальные системы» (БГУИР).  
Система извлекает пару сущностей `(brand, model)` из текста пользовательского отзыва на русском языке с помощью дообученной encoder-модели `DeepPavlov/rubert-base-cased`, предоставляя доступ через REST API (FastAPI) и веб-интерфейс (Streamlit) в Docker-контейнерах.

## Постановка задачи и метрики
- **Вход:** текст отзыва на русском языке (`text`).
- **Выход:** пара `(brand, model)` и оценки уверенности модели (или `Unknown`, если упоминание отсутствует).
- **Данные:** открытый датасет отзывов (`data/raw_reviews.csv`), адаптированный до 800 записей и воспроизводимо разбитый (`random_state=42`) на `train` (560) / `val` (120) / `test` (120).
- **Основная метрика:** `joint_acc` (Joint Exact Match — одновременное точное совпадение бренда и модели), целевой порог `>= 0.80`.
- **Результат на отложенной тестовой выборке (`test.csv`):**
  - `DictionaryBaseline`: `joint_acc = 0.000`
  - `EncoderExtractor` (`DeepPavlov/rubert-base-cased`): `joint_acc = 0.942`

## Структура репозитория
```text
brand-model-extractor/
├── artifacts/
│   └── encoder_model/
│       └── checkpoint.pt        # Веса дообученной модели RuBERT (исключены из Git)
├── data/
│   ├── raw_reviews.csv          # Исходный открытый датасет
│   ├── reviews_dataset.csv      # Адаптированный датасет (800 записей)
│   └── splits/                  # Воспроизводимые выборки train.csv, val.csv, test.csv
├── logs/
│   └── requests.jsonl           # Логи запросов к API, ответов и времени обработки
├── src/
│   ├── dataset.py               # Подготовка датасета и разбиение на train/val/test
│   ├── eda.py                   # Паспорт датасета и разведочный анализ данных (EDA)
│   ├── baseline.py              # Словарно-правиловой baseline (DictionaryBaseline)
│   ├── train.py                 # Дообучение DeepPavlov/rubert-base-cased
│   ├── evaluate.py              # Оценка на test.csv, матрицы ошибок и разбор примеров
│   ├── api.py                   # REST API на FastAPI (/health, /predict) + логирование
│   └── app.py                   # Веб-интерфейс на Streamlit
├── Dockerfile                   # Образ приложения (CPU-сборка PyTorch)
├── docker-compose.yml           # Оркестрация сервисов API и Web
├── .dockerignore                # Исключения для сборки Docker-образа
├── .gitignore                   # Исключения для Git
├── requirements.txt             # Зависимости Python
└── README.md                    # Документация проекта
```

## Запуск через Docker Compose (рекомендуемый способ)
Запуск всей системы (REST API + веб-интерфейс) одной командой без ручной настройки окружения:

```bash
docker compose up --build
```

После запуска сервисы будут доступны по адресам:
- **Веб-интерфейс (Streamlit):** `http://localhost:8501`
- **Документация REST API (Swagger UI / OpenAPI):** `http://localhost:8000/docs`
- **Проверка состояния API (Health check):** `http://localhost:8000/health`

Все запросы к эндпоинту `POST /predict` автоматически логируются в файл `logs/requests.jsonl` (входной текст, предсказания, уверенность и время обработки).

Для остановки контейнеров нажмите `Ctrl + C` или выполните:

```bash
docker compose down
```

## Локальный запуск (без Docker)
1. Создайте и активируйте виртуальное окружение (Windows PowerShell) и установите зависимости:
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   python -m pip install --upgrade pip
   pip install -r requirements.txt
   ```
2. Подготовка данных, EDA, обучение и оценка:
   ```powershell
   python src/dataset.py
   python src/eda.py
   python src/train.py
   python src/evaluate.py
   ```
3. Запуск REST API и веб-интерфейса в двух отдельных терминалах:
   ```powershell
   uvicorn src.api:app --host 127.0.0.1 --port 8000
   streamlit run src/app.py
   ```

## Пример работы с API

Запрос `POST /predict`:
```json
{
  "text": "Отличные наушники JBL, звук чистый, но айфон заряжает медленно"
}
```

Ответ (`200 OK`):
```json
{
  "brand": "Unknown",
  "model": "Unknown",
  "brand_confidence": 0.9802,
  "model_confidence": 0.9591
}
```
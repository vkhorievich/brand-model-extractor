import os
import requests
import streamlit as st

API_URL = os.getenv("API_URL", "http://127.0.0.1:8000")

st.set_page_config(
    page_title="Извлечение бренда и модели из отзывов",
    page_icon="🏷️",
    layout="centered",
)

st.title("Извлечение бренда и модели товара из отзывов")
st.caption("Веб-интерфейс к REST API на базе fine-tuned RuBERT")

# Проверка статуса FastAPI
api_ok = False
try:
    health_resp = requests.get(f"{API_URL}/health", timeout=2)
    if health_resp.ok:
        health_data = health_resp.json()
        api_ok = bool(health_data.get("model_loaded"))
        st.success(
            f"API доступен | Модель загружена: `{api_ok}` | Устройство: `{health_data.get('device', 'cpu')}`"
        )
    else:
        st.warning("API отвечает со статусом ошибки. Проверьте сервер FastAPI.")
except requests.RequestException:
    st.error(
        f"Не удалось подключиться к API по адресу `{API_URL}`. "
        "Сначала запустите сервер: `uvicorn src.api:app --host 127.0.0.1 --port 8000`"
    )

examples = [
    "",
    "Отличные наушники JBL, звук чистый, но айфон заряжает медленно",
    "Часы Honor держат заряд пару дней, экран яркий, всё устраивает",
    "Брал кабель для зарядки, по описанию подходит ко всем смартфонам",
]

selected_example = st.selectbox("Быстрый пример отзыва:", examples)
review_text = st.text_area(
    "Текст отзыва:",
    value=selected_example,
    height=120,
    placeholder="Введите или вставьте текст отзыва на русском языке...",
)

if st.button("Распознать бренд и модель", type="primary"):
    cleaned = review_text.strip()
    if not cleaned:
        st.warning("Пожалуйста, введите текст отзыва.")
    else:
        try:
            resp = requests.post(
                f"{API_URL}/predict",
                json={"text": cleaned},
                timeout=30,
            )
            if resp.status_code == 200:
                data = resp.json()
                st.divider()
                col1, col2 = st.columns(2)
                with col1:
                    st.metric(
                        label="Бренд (brand)",
                        value=data["brand"],
                        delta=f"Уверенность: {data['brand_confidence']:.2%}",
                    )
                with col2:
                    st.metric(
                        label="Модель (model)",
                        value=data["model"],
                        delta=f"Уверенность: {data['model_confidence']:.2%}",
                    )
                with st.expander("Сырой JSON-ответ API"):
                    st.json(data)
            else:
                st.error(f"Ошибка API ({resp.status_code}): {resp.text}")
        except requests.RequestException as exc:
            st.error(f"Ошибка запроса к API: {exc}")
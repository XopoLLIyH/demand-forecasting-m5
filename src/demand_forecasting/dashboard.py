import os

import pandas as pd
import plotly.express as px
import requests
import streamlit as st

API_URL = os.getenv("API_URL", "http://localhost:8000")

st.set_page_config(page_title="Demand Forecasting", page_icon="📦", layout="wide")
st.title("📦 Прогноз спроса и пополнение")
st.caption("M5 · 7–30 дней · leakage-safe validation")

series_id = st.sidebar.text_input("SKU", "item_000")
horizon = st.sidebar.slider("Горизонт, дней", 7, 30, 14)
on_hand = st.sidebar.number_input("Остаток", min_value=0.0, value=20.0)
on_order = st.sidebar.number_input("В пути", min_value=0.0, value=0.0)
lead_time = st.sidebar.slider("Lead time, дней", 1, horizon, min(7, horizon))
service_level = st.sidebar.slider("Service level", 0.50, 0.99, 0.95, 0.01)

if st.button("Рассчитать", type="primary"):
    payload = {
        "series_id": series_id,
        "horizon": horizon,
        "on_hand": on_hand,
        "on_order": on_order,
        "lead_time_days": lead_time,
        "service_level": service_level,
    }
    try:
        response = requests.post(f"{API_URL}/replenishment", json=payload, timeout=30)
        response.raise_for_status()
        result = response.json()
        first, second, third = st.columns(3)
        first.metric("Спрос за lead time", result["lead_time_demand"])
        second.metric("Страховой запас", result["safety_stock"])
        third.metric("Рекомендуемый заказ", result["recommended_order"])
        points = pd.DataFrame(result["points"])
        st.plotly_chart(
            px.line(points, x="date", y="forecast", markers=True, title=f"Прогноз {series_id}"),
            use_container_width=True,
        )
        st.dataframe(points, use_container_width=True, hide_index=True)
    except requests.RequestException as exc:
        detail = exc.response.text if exc.response is not None else str(exc)
        st.error(f"API недоступен: {detail}")

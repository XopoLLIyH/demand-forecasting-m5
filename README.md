# Прогноз спроса для интернет-магазина

Production-style сервис прогнозирования продаж SKU на **7–30 дней** и расчёта
рекомендуемого пополнения. Проект использует подмножество M5 Forecasting и исключает
утечку из будущего при построении признаков и временной валидации.

## Что внутри

- seasonal naive baseline (`t-7`) и глобальные CatBoost / LightGBM модели;
- лаги и rolling-признаки только из прошлого (`shift(1)` перед rolling);
- expanding-window backtest с WMAPE, MAE и signed bias;
- прогноз рекурсивно на 7–30 дней;
- рекомендация заказа: спрос за lead time + safety stock − остаток − товары в пути;
- MLflow для параметров, метрик и артефактов;
- CLI для данных, обучения и прогноза, FastAPI и Streamlit dashboard;
- Docker, GitHub Actions и unit/integration тесты.

## Быстрый старт

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
source .venv/bin/activate
pip install -e ".[all]"
demand-forecast make-demo-data --output data/processed/demo.csv
demand-forecast train data/processed/demo.csv --model baseline
uvicorn demand_forecasting.api:app --reload
```

Swagger: `http://localhost:8000/docs`. Dashboard:

```bash
streamlit run src/demand_forecasting/dashboard.py
```

Demo-данные позволяют проверить весь pipeline без скачивания M5. Для реальных данных
скачайте четыре CSV из Kaggle competition `m5-forecasting-accuracy` в `data/raw/`:

```bash
demand-forecast prepare-m5 data/raw --output data/processed/m5_subset.csv --n-items 100
demand-forecast train data/processed/m5_subset.csv --model catboost --horizon 28
```

Ожидаются `sales_train_validation.csv`, `calendar.csv`, `sell_prices.csv`. Pipeline
оставляет первые N товаров, переводит wide sales в long и присоединяет календарь/цены.

## Команды

```text
demand-forecast make-demo-data [--output PATH] [--n-items 10] [--days 400]
demand-forecast prepare-m5 RAW_DIR [--output PATH] [--n-items 100]
demand-forecast backtest DATA [--model baseline|catboost|lightgbm] [--horizon 28]
demand-forecast train DATA [--model ...] [--horizon 28] [--output artifacts/model.joblib]
demand-forecast predict DATA [--horizon 14] [--output artifacts/forecast.csv]
```

`train` логирует run в MLflow. UI запускается командой `mlflow ui --backend-store-uri
sqlite:///mlflow.db`. Для регулярного batch retraining запустите
`python scripts/retrain.py` из cron, Airflow или Kubernetes CronJob.

## API

- `GET /health` — готовность и сведения о модели;
- `POST /forecast` — прогноз SKU на 7–30 дней;
- `POST /replenishment` — прогноз и рекомендуемый заказ.

Пример:

```bash
curl -X POST http://localhost:8000/replenishment \
  -H "Content-Type: application/json" \
  -d '{"series_id":"item_000","horizon":14,"on_hand":20,"on_order":5,"lead_time_days":7,"service_level":0.95}'
```

Модель хранит историю, поэтому API не принимает будущие продажи от клиента. Для
production историю следует читать из feature store/warehouse при batch-переобучении.

## Валидация и метрики

Фолды имеют вид `train <= cutoff`, `validation = next horizon days`. Признаки на дату
`t` используют только значения до `t`. WMAPE = `sum(|y-yhat|)/sum(|y|)`, MAE — средняя
абсолютная ошибка, bias = `sum(yhat-y)/sum(y)`; положительный bias означает overforecast.
Если суммарный факт равен нулю, WMAPE/bias возвращают `0`, когда ошибка также нулевая,
иначе `inf`.

## Структура

```text
src/demand_forecasting/  data, features, models, backtest, API, dashboard
scripts/retrain.py       entrypoint пакетного переобучения
tests/                   защита от leakage, метрики, API и replenishment
.github/workflows/ci.yml lint + tests
```

## Ограничения

M5 — учебный benchmark: ассортимент и supply constraints упрощены. Рекомендация не
учитывает MOQ, кратность коробки, срок годности и capacity; эти ограничения следует
добавить в слой оптимизации перед реальным заказом поставщику.


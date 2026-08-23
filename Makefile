.PHONY: install test lint demo train api dashboard
install:
	python -m pip install -e ".[all]"
test:
	pytest
lint:
	ruff check .
demo:
	demand-forecast make-demo-data --output data/processed/demo.csv
train:
	demand-forecast train data/processed/demo.csv --model baseline
api:
	uvicorn demand_forecasting.api:app --reload
dashboard:
	streamlit run src/demand_forecasting/dashboard.py


from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    model_path: Path = Path("artifacts/model.joblib")
    mlflow_tracking_uri: str = "sqlite:///mlflow.db"
    mlflow_experiment: str = "demand-forecasting-m5"
    service_level: float = 0.95
    lead_time_days: int = 7


settings = Settings()

import argparse

from demand_forecasting.training import train


def main():
    parser = argparse.ArgumentParser(description="Scheduled batch retraining")
    parser.add_argument("--data", default="data/processed/m5_subset.csv")
    parser.add_argument("--model", choices=["baseline", "catboost", "lightgbm"], default="catboost")
    parser.add_argument("--horizon", type=int, default=28)
    parser.add_argument("--output", default="artifacts/model.joblib")
    args = parser.parse_args()
    train(args.data, args.model, args.horizon, args.output)


if __name__ == "__main__":
    main()

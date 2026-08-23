import numpy as np


def _arrays(y_true, y_pred) -> tuple[np.ndarray, np.ndarray]:
    actual = np.asarray(y_true, dtype=float)
    predicted = np.asarray(y_pred, dtype=float)
    if actual.shape != predicted.shape:
        raise ValueError("y_true and y_pred must have identical shapes")
    return actual, predicted


def mae(y_true, y_pred) -> float:
    actual, predicted = _arrays(y_true, y_pred)
    return float(np.mean(np.abs(actual - predicted)))


def wmape(y_true, y_pred) -> float:
    actual, predicted = _arrays(y_true, y_pred)
    denominator = np.abs(actual).sum()
    error = np.abs(actual - predicted).sum()
    if denominator == 0:
        return 0.0 if error == 0 else float("inf")
    return float(error / denominator)


def bias(y_true, y_pred) -> float:
    actual, predicted = _arrays(y_true, y_pred)
    denominator = actual.sum()
    error = (predicted - actual).sum()
    if denominator == 0:
        return 0.0 if error == 0 else float("inf")
    return float(error / denominator)


def all_metrics(y_true, y_pred) -> dict[str, float]:
    return {
        "wmape": wmape(y_true, y_pred),
        "mae": mae(y_true, y_pred),
        "bias": bias(y_true, y_pred),
    }

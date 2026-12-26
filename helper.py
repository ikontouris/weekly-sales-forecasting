"""Shared utilities for one-week-ahead sales forecasting."""

import pickle
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from statsmodels.tsa.arima.model import ARIMA


def summarize_sales(daily_sales: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Sum observed daily sales by month and by Monday–Sunday week."""
    monthly_sales = daily_sales.resample("ME").sum()
    weekly_sales = daily_sales.resample("W-MON", closed="left", label="left").sum()
    return monthly_sales, weekly_sales


class _ForecastUnpickler(pickle.Unpickler):
    """Rebuild legacy weekly indexes whose frequency is stored only on the index."""

    def find_class(self, module, name):
        if (module, name) == ("pandas.core.indexes.datetimes", "_new_DatetimeIndex"):
            return lambda cls, state: pd.DatetimeIndex(**state)
        return super().find_class(module, name)


def arima_models(df, time_period, order, seasonal_order=(0, 0, 0, 0), period="validation"):
    """Forecast each week from prior observations, reusing cached SARIMA forecasts."""
    is_seasonal = seasonal_order != (0, 0, 0, 0)
    if is_seasonal:
        order_str = "_".join(map(str, order))
        seasonal_order_str = "_".join(map(str, seasonal_order))
        cache = Path(f"SARIMA_{order_str}_{seasonal_order_str}_{period}.pkl")
        if cache.exists():
            try:
                predictions = pd.read_pickle(cache)
            except AssertionError:
                # pandas checks for duplicate frequency metadata in older caches.
                with cache.open("rb") as stream:
                    predictions = _ForecastUnpickler(stream).load()
            if not predictions.index.equals(time_period):
                raise ValueError(f"{cache} does not match the requested forecast dates.")
            return predictions

    predictions = []
    for cutoff in time_period.shift(-1):
        model = ARIMA(df.loc[:cutoff], order=order, seasonal_order=seasonal_order)
        predictions.append(model.fit().forecast(steps=1).iloc[0])

    result = pd.Series(predictions, index=time_period)
    if is_seasonal:
        result.to_pickle(cache)
    return result


def evaluate_model(y_true, y_pred):
    """Return MAE in sales units and MAPE in percent for nonzero weekly totals."""
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    errors = np.abs(y_true - y_pred)
    mae = errors.mean()
    mape = (errors / np.abs(y_true)).mean() * 100
    return {"MAE": mae, "MAPE": mape}


def load_test_results(path="test_results.csv"):
    """Read the shared comparison or start an empty table on the first run."""
    if not Path(path).exists():
        return pd.DataFrame(columns=["MAE", "MAPE"], dtype=float)
    results = pd.read_csv(path, index_col=0, float_precision="round_trip")
    return results.rename(index={"Seasona Baseline": "Seasonal Baseline"})


def save_test_results(scores, path="test_results.csv"):
    """Update only the named models and keep the comparison sorted by MAE."""
    results = load_test_results(path)
    for name, metrics in scores.items():
        results.loc[name] = metrics
    results.sort_values("MAE").to_csv(path)


def plot_forecast(y_true, y_pred, model_name):
    """Compare actual sales and forecasts on the same weekly timeline."""
    _, ax = plt.subplots(figsize=(10, 5))
    y_true.plot(ax=ax, label="Actual", marker=".", grid=True)
    y_pred.plot(ax=ax, color="r", marker=".", label=f"{model_name} Forecast")
    ax.set_title(f"{model_name} vs Actual Sales")
    ax.set_ylabel("Weekly Sales")
    plt.legend()
    plt.show()


def inverse_transform(series, scaler):
    """Restore sales units while preserving the original array shape."""
    return scaler.inverse_transform(series.reshape(-1, 1)).reshape(series.shape)


def plot_series(input_seq, target_seq=None, pred_seq=None):
    """Show the input history and any targets or predictions after the cutoff."""
    plt.figure(figsize=(10, 4))
    plt.plot(range(len(input_seq)), input_seq[:, 0], label="Input")

    if target_seq is not None:
        plt.plot(
            range(len(input_seq), len(input_seq) + len(target_seq)),
            target_seq[:, 0],
            "bo-",
            label="Target",
        )
    if pred_seq is not None:
        plt.plot(
            range(len(input_seq), len(input_seq) + len(pred_seq)),
            pred_seq[:, 0],
            "rx--",
            label="Prediction",
        )

    plt.axvline(len(input_seq) - 1, color="k", linestyle=":")
    plt.legend()
    plt.grid(True)
    plt.show()


def make_windows(series, past_steps, future_steps):
    """Pair each overlapping history window with its immediately following targets."""
    X, Y = [], []
    for i in range(len(series) - past_steps - future_steps + 1):
        split = i + past_steps
        X.append(series[i:split])
        Y.append(series[split:split + future_steps])
    return np.array(X), np.array(Y)


def to_windows(dataset, length):
    """Create full-length TensorFlow windows with a one-step stride."""
    dataset = dataset.window(length, shift=1, drop_remainder=True)
    return dataset.flat_map(lambda window_ds: window_ds.batch(length))


def to_seq2seq_dataset(
    series, seq_length, ahead, target_col=0, batch_size=16, shuffle=False, seed=42
):
    """Pair every input step with its next observations for sequence training."""
    import tensorflow as tf

    ds = to_windows(tf.data.Dataset.from_tensor_slices(series), ahead + 1)
    ds = to_windows(ds, seq_length).map(lambda s: (s[:, 0, :], s[:, 1:, target_col]))
    if shuffle:
        ds = ds.shuffle(8 * batch_size, seed=seed)
    return ds.batch(batch_size)

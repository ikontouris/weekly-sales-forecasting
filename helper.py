from tensorflow.keras.models import Sequential, clone_model
from tensorflow import keras
from tensorflow.keras.layers import InputLayer, Conv2D, MaxPooling2D, Flatten, Dropout, Dense


def summarize_sales(daily_sales: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    df = daily_sales.copy()
    monthly_sales = df.resample("ME").sum()
    weekly_sales = df.resample("W-MON",closed= "left",label="left").sum()
    return (monthly_sales,weekly_sales)


def arima_models(df, time_period, order, seasonal_order=(0,0,0,0), period = "validation"):
    is_seasonal= seasonal_order != (0,0,0,0)
    if is_seasonal:
        order_str = "_".join(map(str,order))
        seasonal_order_str = "_".join(map(str,seasonal_order))
        file_name = f"SARIMA_{order_str}_{seasonal_order_str}_{period}.pkl"
        if Path(file_name).exists():
            return pd.read_pickle(file_name)
    y_preds= []
    for today in time_period.shift(-1):
        model = ARIMA(df.loc[:today],
                      order= order,
                      seasonal_order = seasonal_order)
        model = model.fit()
        y_pred = model.forecast(steps=1).iloc[0]
        y_preds.append(y_pred)
    result = pd.Series(y_preds,index=time_period)
    if is_seasonal:
        result.to_pickle(file_name)
    return result

def evaluate_model(y_true,y_pred):
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)

    errors = np.abs(y_true-y_pred)

    mae = errors.mean()
    mape = (errors / np.abs(y_true)).mean()*100
    return {"MAE": mae, "MAPE": mape}

# Function that plot actual vs predictions
def plot_forecast(y_true, y_pred, model_name):
    fig, ax = plt.subplots(figsize=(10, 5))

    y_true.plot(ax=ax, label="Actual", marker=".", grid=True)
    y_pred.plot(ax=ax, color="r", marker=".", label=f"{model_name} Forecast")

    ax.set_title(f"{model_name} vs Actual Sales")
    ax.set_ylabel("Weekly Sales")
    plt.legend()
    plt.show()

    
def inverse_transform(series, scaler):
    return scaler.inverse_transform(series.reshape(-1,1)).reshape(series.shape)

# Function that plot seq
def plot_series(input_seq, target_seq=None, pred_seq=None):
    plt.figure(figsize=(10, 4))
    plt.plot(range(len(input_seq)), input_seq[:, 0], label="Input")
    
    if target_seq is not None:
        plt.plot(
            range(len(input_seq), len(input_seq) + len(target_seq)),
            target_seq[:, 0],
            "bo-",
            label="Target"
        )
    
    if pred_seq is not None:
        plt.plot(
            range(len(input_seq), len(input_seq) + len(pred_seq)),
            pred_seq[:, 0],
            "rx--",
            label="Prediction"
        )
    
    plt.axvline(len(input_seq) - 1, color="k", linestyle=":")
    plt.legend()
    plt.grid(True)
    plt.show()


# Function that makes windows of data to be used with the RNNs
def make_windows(series, past_steps, future_steps):
    X, Y = [], []
    for i in range(len(series) - past_steps - future_steps + 1):
        past = series[i:i + past_steps]
        future = series[i + past_steps:i + past_steps + future_steps]
        X.append(past)
        Y.append(future)
    X = np.array(X)[...]
    Y = np.array(Y)[...]
    return X, Y

# Function what creates windows
def to_windows(dataset, length):
    dataset = dataset.window(length, shift=1, drop_remainder=True)
    return dataset.flat_map(lambda window_ds: window_ds.batch(length))

# Function that creates the tensor form for training
def to_seq2seq_dataset(series, seq_length, ahead, target_col=0, batch_size=16, shuffle=False, seed=42):
    ds = to_windows(tf.data.Dataset.from_tensor_slices(series), ahead + 1)
    ds = to_windows(ds, seq_length).map(lambda S: (S[:, 0, :], S[:, 1:, target_col]))
    if shuffle:
        ds = ds.shuffle(8 * batch_size, seed=seed)
    return ds.batch(batch_size)
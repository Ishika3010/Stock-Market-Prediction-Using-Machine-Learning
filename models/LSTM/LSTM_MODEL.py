# LSTM MODEL

import os
import numpy as np
import pandas as pd
import yfinance as yf
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout

os.makedirs("NextDay_LSTM_Output/Plots", exist_ok=True)
os.makedirs("NextDay_LSTM_Output/Predictions", exist_ok=True)

stocks = [
    "RELIANCE.NS",
    "TCS.NS",
    "INFY.NS",
    "HDFCBANK.NS",
    "ICICIBANK.NS"
]

LOOKBACK = 60
results = []

for stock in stocks:

    print("\n" + "="*60)
    print(stock)
    print("="*60)

    df = yf.download(
        stock,
        start="2015-01-01",
        end="2025-01-01",
        auto_adjust=True,
        progress=False
    )

    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)

    close = df[["Close"]].copy()

    scaler = MinMaxScaler()
    scaled = scaler.fit_transform(close)

    X = []
    y = []
    dates = []

    # predict next day using previous 60 days
    for i in range(LOOKBACK, len(scaled)-1):
        X.append(scaled[i-LOOKBACK:i])
        y.append(scaled[i+1])
        dates.append(close.index[i+1])

    X = np.array(X)
    y = np.array(y)

    split = int(len(X)*0.8)

    X_train = X[:split]
    X_test = X[split:]

    y_train = y[:split]
    y_test = y[split:]

    test_dates = dates[split:]

    model = Sequential()

    model.add(
        LSTM(
            256,
            return_sequences=True,
            input_shape=(X_train.shape[1], X_train.shape[2])
        )
    )

    model.add(Dropout(0.3))

    model.add(LSTM(256))

    model.add(Dropout(0.3))

    model.add(Dense(32, activation="relu"))

    model.add(Dense(1))

    model.compile(
        optimizer="adam",
        loss="mse"
    )

    history = model.fit(
        X_train,
        y_train,
        epochs=90,
        batch_size=512,
        validation_data=(X_test, y_test),
        verbose=1
    )

    pred_scaled = model.predict(X_test, verbose=0)

    mse = mean_squared_error(y_test, pred_scaled)
    rmse = np.sqrt(mse)
    mae = mean_absolute_error(y_test, pred_scaled)
    r2 = r2_score(y_test, pred_scaled)

    print(f"MSE={mse:.6f}")
    print(f"RMSE={rmse:.6f}")
    print(f"MAE={mae:.6f}")
    print(f"R2={r2:.6f}")

    actual = scaler.inverse_transform(y_test.reshape(-1,1)).flatten()
    pred = scaler.inverse_transform(pred_scaled).flatten()

    pd.DataFrame({
        "Date": test_dates,
        "Actual_Next_Close": actual,
        "Predicted_Next_Close": pred
    }).to_csv(
        f"NextDay_LSTM_Output/Predictions/{stock}_Predictions.csv",
        index=False
    )

    plt.figure(figsize=(12,6))
    plt.plot(test_dates, actual, label="Actual")
    plt.plot(test_dates, pred, label="Predicted")
    plt.title(f"{stock} Next-Day Close Prediction")
    plt.xlabel("Date")
    plt.ylabel("Close Price")
    plt.xticks(rotation=45)
    plt.legend()
    plt.tight_layout()
    plt.savefig(
        f"NextDay_LSTM_Output/Plots/{stock}.png",
        dpi=300
    )
    plt.close("all")

    results.append([stock,mse,rmse,mae,r2])

results_df = pd.DataFrame(
    results,
    columns=["Stock","MSE","RMSE","MAE","R2"]
)

results_df.to_csv(
    "NextDay_LSTM_Output/LSTM_Metrics.csv",
    index=False
)

print(results_df)
print("\nOutputs saved in NextDay_LSTM_Output/")

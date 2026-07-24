# ==========================================================
# PAPER REPLICATION
# NEXT-DAY STOCK PRICE PREDICTION
# Gradient Descent Regression (From Scratch)
# ==========================================================

import os
import numpy as np
import pandas as pd
import yfinance as yf
import matplotlib.pyplot as plt

from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import (
    mean_squared_error,
    mean_absolute_error,
    r2_score
)

# ==========================================================
# OUTPUT FOLDERS
# ==========================================================

OUTPUT_DIR = "NextDay_Regression_Output"

os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(f"{OUTPUT_DIR}/Plots", exist_ok=True)
os.makedirs(f"{OUTPUT_DIR}/Predictions", exist_ok=True)
os.makedirs(f"{OUTPUT_DIR}/Coefficients", exist_ok=True)
os.makedirs(f"{OUTPUT_DIR}/Loss", exist_ok=True)

# ==========================================================
# GRADIENT DESCENT REGRESSION CLASS
# ==========================================================

class GDRegression:

    def __init__(self, learning_rate=0.01, epochs=1000):

        self.learning_rate = learning_rate
        self.epochs = epochs
        self.weights = None
        self.bias = 0.0
        self.loss_history = []

    def fit(self, X, y):

        m, n = X.shape

        self.weights = np.zeros(n)
        self.bias = 0.0

        for epoch in range(self.epochs):

            # Forward Pass
            predictions = np.dot(X, self.weights) + self.bias

            # Error
            error = predictions - y

            # Mean Squared Error
            mse = np.mean(error ** 2)

            self.loss_history.append(mse)

            # Gradients
            dw = (2 / m) * np.dot(X.T, error)
            db = (2 / m) * np.sum(error)

            # Update Parameters
            self.weights -= self.learning_rate * dw
            self.bias -= self.learning_rate * db

            # Print Progress
            if (epoch + 1) % 100 == 0:

                print(
                    f"Epoch {epoch+1}/{self.epochs}"
                    f" | Train MSE = {mse:.6f}"
                )

    def predict(self, X):

        return np.dot(X, self.weights) + self.bias

# ==========================================================
# STOCK LIST
# ==========================================================

stocks = [

    "RELIANCE.NS",
    "TCS.NS",
    "INFY.NS",
    "HDFCBANK.NS",
    "ICICIBANK.NS"

]

# ==========================================================
# STORE FINAL RESULTS
# ==========================================================

results = []

print("=" * 70)
print("NEXT-DAY STOCK PRICE PREDICTION")
print("Gradient Descent Regression")
print("=" * 70)
# ==========================================================
# MAIN LOOP
# ==========================================================

for stock in stocks:

    print("\n" + "=" * 70)
    print(f"Processing : {stock}")
    print("=" * 70)

    # ======================================================
    # DOWNLOAD STOCK DATA
    # ======================================================

    df = yf.download(
        stock,
        start="2015-01-01",
        end="2025-01-01",
        auto_adjust=True,
        progress=False,
        threads=False
    )

    # Skip if no data
    if df.empty:
        print(f"No data found for {stock}")
        continue

    # Handle MultiIndex Columns
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)

    # Keep Required Columns
    df = df[
        [
            "Open",
            "High",
            "Low",
            "Volume",
            "Close"
        ]
    ].copy()

    # ======================================================
    # CREATE NEXT-DAY TARGET
    # ======================================================

    df["Target"] = df["Close"].shift(-1)

    # Remove last row (Target becomes NaN)
    df.dropna(inplace=True)

    # Save dates
    dates = df.index

    # ======================================================
    # FEATURES & TARGET
    # ======================================================

    X = df[
        [
            "Open",
            "High",
            "Low",
            "Volume"
        ]
    ]

    y = df["Target"]

    # ======================================================
    # NORMALIZATION
    # ======================================================

    x_scaler = MinMaxScaler()

    y_scaler = MinMaxScaler()

    X_scaled = x_scaler.fit_transform(X)

    y_scaled = y_scaler.fit_transform(
        y.values.reshape(-1, 1)
    ).flatten()

    # ======================================================
    # TRAIN TEST SPLIT
    # ======================================================

    split = int(len(X_scaled) * 0.80)

    X_train = X_scaled[:split]
    X_test = X_scaled[split:]

    y_train = y_scaled[:split]
    y_test = y_scaled[split:]

    test_dates = dates[split:]

    print(f"Training Samples : {len(X_train)}")
    print(f"Testing Samples  : {len(X_test)}")

    # ======================================================
    # TRAIN MODEL
    # ======================================================

    model = GDRegression(
        learning_rate=0.01,
        epochs=1000
    )

    model.fit(
        X_train,
        y_train
    )

    # ======================================================
    # PREDICT
    # ======================================================

    pred_scaled = model.predict(X_test)

    # Convert back to original scale

    actual = y_scaler.inverse_transform(
        y_test.reshape(-1, 1)
    ).flatten()

    predicted = y_scaler.inverse_transform(
        pred_scaled.reshape(-1, 1)
    ).flatten()

    print("Prediction Completed.")
        # ======================================================
    # PERFORMANCE METRICS
    # ======================================================

    mse = mean_squared_error(actual, predicted)
    rmse = np.sqrt(mse)
    mae = mean_absolute_error(actual, predicted)
    r2 = r2_score(actual, predicted)

    print("\nModel Performance")
    print("-------------------------------")
    print(f"MSE  : {mse:.4f}")
    print(f"RMSE : {rmse:.4f}")
    print(f"MAE  : {mae:.4f}")
    print(f"R²   : {r2:.4f}")

    results.append([
        stock,
        mse,
        rmse,
        mae,
        r2
    ])

    # ======================================================
    # SAVE PREDICTIONS
    # ======================================================

    prediction_df = pd.DataFrame({
        "Date": test_dates,
        "Actual_Close": actual,
        "Predicted_Close": predicted
    })

    prediction_df.to_csv(
        f"{OUTPUT_DIR}/Predictions/{stock}_Predictions.csv",
        index=False
    )

    # ======================================================
    # SAVE COEFFICIENTS
    # ======================================================

    coefficient_df = pd.DataFrame({
        "Feature": [
            "Open",
            "High",
            "Low",
            "Volume"
        ],
        "Coefficient": model.weights
    })

    coefficient_df.to_csv(
        f"{OUTPUT_DIR}/Coefficients/{stock}_Coefficients.csv",
        index=False
    )

    # ======================================================
    # SAVE TRAINING LOSS
    # ======================================================

    loss_df = pd.DataFrame({
        "Epoch": np.arange(1, len(model.loss_history) + 1),
        "Training_MSE": model.loss_history
    })

    loss_df.to_csv(
        f"{OUTPUT_DIR}/Loss/{stock}_Loss.csv",
        index=False
    )

    # ======================================================
    # ACTUAL VS PREDICTED GRAPH
    # ======================================================

    plt.figure(figsize=(14, 7))

    plt.plot(
        test_dates,
        actual,
        color="royalblue",
        linewidth=2.5,
        label="Actual Price"
    )

    plt.plot(
        test_dates,
        predicted,
        color="darkorange",
        linewidth=2.5,
        label="Predicted Price"
    )

    plt.title(
        f"{stock} - Next-Day Stock Price Prediction\nGradient Descent Regression",
        fontsize=18,
        fontweight="bold"
    )

    plt.xlabel(
        "Date",
        fontsize=14
    )

    plt.ylabel(
        "Closing Price (INR)",
        fontsize=14
    )

    plt.legend(
        fontsize=12,
        loc="upper left"
    )

    plt.grid(
        True,
        linestyle="--",
        alpha=0.4
    )

    plt.xticks(
        rotation=45,
        fontsize=11
    )

    plt.yticks(
        fontsize=11
    )

    plt.tight_layout()

    plt.savefig(
        f"{OUTPUT_DIR}/Plots/{stock}.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    print(f"{stock} Completed Successfully")
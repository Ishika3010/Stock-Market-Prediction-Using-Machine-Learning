# 📈 Stock Market Prediction Using Machine Learning

> Comparative analysis of Gradient Descent Regression and Long Short-Term Memory (LSTM) models for stock price prediction using Python and Yahoo Finance data.

![Python](https://img.shields.io/badge/Python-3.11-blue)
![Machine Learning](https://img.shields.io/badge/Machine-Learning-green)
![Deep Learning](https://img.shields.io/badge/LSTM-red)
![Scikit Learn](https://img.shields.io/badge/Scikit--Learn-orange)
![TensorFlow](https://img.shields.io/badge/TensorFlow-DeepLearning-FF6F00)
![License](https://img.shields.io/badge/License-MIT-yellow)

---

# Project Overview

This project presents a comparative study of **Gradient Descent Regression** and **Long Short-Term Memory (LSTM)** models for stock price prediction.

The study replicates and extends an existing research paper by applying both models to multiple Indian stocks using historical market data obtained from **Yahoo Finance (yfinance)**.

Unlike the original paper, which focused on a single company, this implementation evaluates model performance across five major Indian stocks.

---

# Objectives

- Replicate an existing stock market prediction research paper.
- Implement Gradient Descent Regression from scratch.
- Develop an LSTM model for sequential time-series forecasting.
- Compare machine learning and deep learning approaches.
- Evaluate prediction accuracy using standard performance metrics.
- Analyze model performance across multiple Indian companies.

---

# Stocks Analyzed

- Reliance Industries
- Infosys
- Tata Consultancy Services (TCS)
- HDFC Bank
- ICICI Bank

---

# Repository Structure

```
Stock-Market-Prediction-Using-Machine-Learning/

├── README.md
├── LICENSE
├── .gitignore
├── requirements.txt
│
├── docs/
│   └── Replicated_Research_Paper.pdf
│
├── models/
│   ├── Regression/
│   │   └── regression_model.py
│   │
│   └── LSTM/
│       └── lstm_model.py
│
└── outputs/
    ├── Regression_Results/
    └── LSTM_Results/
```

---

# Methodology

## Data Collection

Historical stock market data was collected using the **Yahoo Finance API (yfinance)**.

Input features include:

- Open
- High
- Low
- Close
- Volume

---

## Machine Learning Model

### Gradient Descent Regression

The regression model predicts stock prices using numerical optimization and linear relationships between market variables.

Performance was evaluated using:

- R² Score
- RMSE
- MAE
- MSE

---

## Deep Learning Model

### Long Short-Term Memory (LSTM)

The LSTM model captures temporal dependencies in stock price movements.

Model architecture:

- Two LSTM layers
- Dropout Regularization
- Dense Layers
- Mean Squared Error Loss

---

# Model Comparison: ICICI Bank

One of the most significant findings of this study is the performance difference between the traditional Gradient Descent Regression model and the LSTM model for **ICICI Bank**.

The regression model struggled to capture the complex nonlinear movement of stock prices, whereas the LSTM model successfully learned the temporal patterns and closely followed the actual market trend.

---

## Gradient Descent Regression

![ICICI Regression Prediction](images/icici_regression_prediction.png)

*Figure 1. Actual vs Predicted closing prices using Gradient Descent Regression. The model underestimates the stock price and fails to capture the upward trend accurately.*

---

## LSTM Prediction

![ICICI LSTM Prediction](images/icici_lstm_prediction.png)

*Figure 2. Actual vs Predicted closing prices using the LSTM model. The predicted values closely follow the actual stock prices, demonstrating the ability of LSTM to learn sequential market patterns.*

---

### Key Observation

For ICICI Bank, the LSTM model significantly outperformed the Gradient Descent Regression model by capturing nonlinear trends and reducing prediction error.

This comparison highlights the advantage of deep learning models over traditional regression techniques for financial time-series forecasting.

# Technologies Used

- Python
- Pandas
- NumPy
- Matplotlib
- Scikit-learn
- TensorFlow / Keras
- yfinance

---

# Model Evaluation

The following metrics were used to compare model performance:

- R² Score
- Root Mean Squared Error (RMSE)
- Mean Absolute Error (MAE)
- Mean Squared Error (MSE)

Performance results and prediction outputs are available in the **outputs** directory.

---

# Key Features

- Research paper replication
- Machine Learning implementation
- Deep Learning implementation
- Comparative performance analysis
- Time-series forecasting
- Financial data analysis
- Multiple stock evaluation

---

# How to Run

Clone the repository

```bash
git clone https://github.com/YOUR_GITHUB_USERNAME/Stock-Market-Prediction-Using-Machine-Learning.git
```

Install dependencies

```bash
pip install -r requirements.txt
```

Run Regression Model

```bash
cd models/Regression
python regression_model.py
```

Run LSTM Model

```bash
cd models/LSTM
python lstm_model.py
```

---

# Research Paper

This project is based on the methodology proposed in the replicated research paper.

The original paper is available in the **docs** directory.

---

# Future Improvements

- Transformer-based forecasting models
- Attention-based LSTM
- Hyperparameter optimization
- Feature importance analysis
- Multi-step forecasting
- Portfolio optimization integration

---

# Author

**Ishika Singh**

M.Sc. Economics

Indian Institute of Technology Kanpur

---

# License

This project is released under the MIT License.
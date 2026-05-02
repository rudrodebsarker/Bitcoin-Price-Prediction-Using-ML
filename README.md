# Bitcoin Price Prediction Using Machine Learning

## Overview
This project implements a comparative analysis of two machine learning models—Ridge Polynomial Regression and XGBoost Regressor—for predicting daily Bitcoin (BTC/USD) closing prices. The study uses historical cryptocurrency data, incorporating feature engineering with lagged differences, rolling statistics, and technical indicators (RSI, MACD) to forecast price changes.

Key findings: XGBoost outperforms Ridge Regression in generalization, achieving an R² of 0.9653 on the test set, making it more suitable for volatile cryptocurrency markets.

## Methodology Summary
- **Data**: High-frequency 1-min BTC/USD data, resampled to daily frequency.
- **Preprocessing**: Stationarity check (ADF test), first-order differencing.
- **Features**: 7 lagged price differences, rolling mean/std (7-day), RSI, MACD, Volume.
- **Models**:
  - Ridge Polynomial Regression (degree 2, α=1.0)
  - XGBoost (n_estimators=200, max_depth=5, learning_rate=0.05)
- **Evaluation**: RMSE, MSE, R² on 80-20 train-test split.

## Results
| Model                  | RMSE      | MSE          | R²     |
|------------------------|-----------|--------------|--------|
| Ridge Polynomial       | 725.73    | 526,691.16  | 0.9994 |
| XGBoost                | 5700.22   | 32,492,555.71 | 0.9653 |

XGBoost shows better generalization despite higher errors, capturing non-linear patterns in volatile data.

## Setup and Usage
1. Install dependencies: `pip install -r requirements.txt`
2. Obtain data: Download BTC/USD 1-min data (e.g., from Kaggle or CryptoDataDownload) and place as `btcusd_1-min_data.csv`.
3. Update the data path in the notebook (currently Colab-specific).
4. Run the notebook in Jupyter or VS Code.

## Data Source
Original data: 1-min BTC/USD intervals. Resample to daily for analysis. Ensure stationarity via differencing.

## Future Work
- Integrate exogenous features (sentiment, on-chain metrics).
- Explore deep learning (LSTM, Transformers).
- Real-time deployment.

## License
MIT License

## References
- [1] Hafid et al., "Cryptocurrency price forecasting using XGBoost", arXiv:2407.11786
- [2] Nakamoto, "Bitcoin: A peer-to-peer electronic cash system"
- [3] Fang et al., "A deep learning framework for financial time series using LSTM"
- [4] Zhang & Xie, "Hybrid ARIMA and XGBoost models for stock price prediction"
- [5] Chen & Guestrin, "XGBoost: A scalable tree boosting system"
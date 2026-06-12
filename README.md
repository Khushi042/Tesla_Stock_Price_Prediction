# Tesla Stock Price Prediction Using Deep Learning

## Overview

This project predicts Tesla stock closing prices using Deep Learning models including SimpleRNN and LSTM.

The goal is to forecast stock prices for:
- 1 Day Ahead
- 5 Days Ahead
- 10 Days Ahead

and compare the performance of different recurrent neural network architectures.

---

## Features

- Data Cleaning & Preprocessing
- Exploratory Data Analysis (EDA)
- Moving Average Analysis
- Daily Return Analysis
- SimpleRNN Model
- LSTM Model
- Model Performance Comparison
- Future Forecasting
- Streamlit Dashboard

---

## Technologies Used

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-Learn
- TensorFlow / Keras
- Streamlit

---

## Results

### SimpleRNN

- RMSE: 16.21
- MAE: 10.54
- R² Score: 0.9501

### LSTM

- RMSE: 29.46
- MAE: 21.14
- R² Score: 0.8353

SimpleRNN achieved better performance on this dataset.

---

## Future Forecasts

- 1-Day Forecast: 718.22
- 5-Day Forecast: 709.37
- 10-Day Forecast: 677.36

---

## Run Locally

```bash
pip install -r requirements.txt
streamlit run app.py
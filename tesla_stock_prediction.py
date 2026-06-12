import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

from sklearn.preprocessing import MinMaxScaler
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout, SimpleRNN, LSTM
from tensorflow.keras.callbacks import EarlyStopping
import numpy as np

df = pd.read_csv("TSLA.csv")

print(df.head())
print("\n")

print(df.info())
print("\n")

print(df.describe())

print("Missing Values:")
print(df.isnull().sum())

df['Date'] = pd.to_datetime(df['Date'])

df.set_index('Date', inplace=True)

print(df.head())

# Used Close Price only
data = df[['Close']]

# Scale data
scaler = MinMaxScaler(feature_range=(0, 1))
scaled_data = scaler.fit_transform(data)

print("Scaled Data Shape:", scaled_data.shape)

def create_dataset(dataset, time_step=60):

    X = []
    y = []

    for i in range(time_step, len(dataset)):
        X.append(dataset[i-time_step:i, 0])
        y.append(dataset[i, 0])

    return np.array(X), np.array(y)


X, y = create_dataset(scaled_data, 60)

print("X Shape:", X.shape)
print("y Shape:", y.shape)

split = int(len(X) * 0.8)

X_train = X[:split]
X_test = X[split:]

y_train = y[:split]
y_test = y[split:]

print("Training Samples:", X_train.shape[0])
print("Testing Samples:", X_test.shape[0])

X_train = X_train.reshape(
    X_train.shape[0],
    X_train.shape[1],
    1
)

X_test = X_test.reshape(
    X_test.shape[0],
    X_test.shape[1],
    1
)

print("X_train Shape:", X_train.shape)
print("X_test Shape:", X_test.shape)

early_stop = EarlyStopping(
    monitor='val_loss',
    patience=10,
    restore_best_weights=True
)

rnn_model = Sequential()

rnn_model.add(
    SimpleRNN(
        units=50,
        return_sequences=False,
        input_shape=(60, 1)
    )
)

rnn_model.add(Dropout(0.2))

rnn_model.add(Dense(1))

rnn_model.compile(
    optimizer='adam',
    loss='mean_squared_error'
)

rnn_model.summary()

history_rnn = rnn_model.fit(
    X_train,
    y_train,
    epochs=50,
    batch_size=32,
    validation_data=(X_test, y_test),
    callbacks=[early_stop],
    verbose=1
)

print("SimpleRNN Training Completed")

lstm_model = Sequential()

lstm_model.add(
    LSTM(
        units=100,
        return_sequences=True,
        input_shape=(60,1)
    )
)

lstm_model.add(Dropout(0.2))

lstm_model.add(
    LSTM(
        units=50,
        return_sequences=False
    )
)

lstm_model.add(Dropout(0.2))

lstm_model.add(Dense(25))

lstm_model.add(Dense(1))

lstm_model.compile(
    optimizer='adam',
    loss='mean_squared_error'
)

lstm_model.summary()

history_lstm = lstm_model.fit(
    X_train,
    y_train,
    epochs=50,
    batch_size=32,
    validation_data=(X_test,y_test),
    callbacks=[early_stop],
    verbose=1
)

print("LSTM TRAINING COMPLETE")

rnn_predictions = rnn_model.predict(X_test)

lstm_predictions = lstm_model.predict(X_test)

rnn_predictions = scaler.inverse_transform(rnn_predictions)
lstm_predictions = scaler.inverse_transform(lstm_predictions)

y_test_actual = scaler.inverse_transform(
    y_test.reshape(-1,1)
)

rnn_rmse = np.sqrt(
    mean_squared_error(
        y_test_actual,
        rnn_predictions
    )
)

rnn_mae = mean_absolute_error(
    y_test_actual,
    rnn_predictions
)

rnn_r2 = r2_score(
    y_test_actual,
    rnn_predictions
)

print("RNN Results")
print("RMSE:", rnn_rmse)
print("MAE:", rnn_mae)
print("R2:", rnn_r2)

lstm_rmse = np.sqrt(
    mean_squared_error(
        y_test_actual,
        lstm_predictions
    )
)

lstm_mae = mean_absolute_error(
    y_test_actual,
    lstm_predictions
)

lstm_r2 = r2_score(
    y_test_actual,
    lstm_predictions
)

print("\nLSTM Results")
print("RMSE:", lstm_rmse)
print("MAE:", lstm_mae)
print("R2:", lstm_r2)

comparison = pd.DataFrame({

    'Model': ['SimpleRNN', 'LSTM'],

    'RMSE': [rnn_rmse, lstm_rmse],

    'MAE': [rnn_mae, lstm_mae],

    'R2 Score': [rnn_r2, lstm_r2]

})

print(comparison)

plt.figure(figsize=(15,6))

plt.plot(
    y_test_actual,
    label='Actual Price'
)

plt.plot(
    lstm_predictions,
    label='Predicted Price'
)

last_60_days = scaled_data[-60:]

future_input = last_60_days.reshape(1, 60, 1)

future_predictions = []

for i in range(10):

    pred = rnn_model.predict(
        future_input,
        verbose=0
    )

    future_predictions.append(pred[0][0])

    future_input = np.append(
        future_input[:,1:,:],
        [[[pred[0][0]]]],
        axis=1
    )

future_predictions = np.array(
    future_predictions
).reshape(-1,1)

future_predictions = scaler.inverse_transform(
    future_predictions
)

print("\nFuture Forecasts")

print("1-Day Prediction:",
      future_predictions[0][0])

print("5-Day Prediction:",
      future_predictions[4][0])

print("10-Day Prediction:",
      future_predictions[9][0])

# 1-Day Forecast
plt.figure(figsize=(8,5))

plt.plot(
    [0, 1],
    [df['Close'].iloc[-1], future_predictions[0][0]],
    marker='o'
)

plt.title("1-Day Forecast")
plt.xlabel("Day")
plt.ylabel("Closing Price")
plt.xticks([0,1], ["Last Actual Day", "Day 1"])
plt.grid(True)
plt.show()

# 5-Day Forecast
plt.figure(figsize=(10,5))

days = range(0,6)

prices = [df['Close'].iloc[-1]] + \
         future_predictions[:5].flatten().tolist()

plt.plot(
    days,
    prices,
    marker='o',
    linewidth=2
)

plt.title("5-Day Tesla Stock Forecast")
plt.xlabel("Days")
plt.ylabel("Predicted Closing Price")
plt.grid(True)
plt.show()

# 10-Day Forecast
plt.figure(figsize=(12,6))

plt.plot(
    range(1,11),
    future_predictions,
    marker='o',
    linewidth=2
)

plt.title("Tesla Stock Forecast for Next 10 Days")
plt.xlabel("Future Days")
plt.ylabel("Predicted Closing Price")
plt.grid(True)
plt.show()

#Chart 1
plt.figure(figsize=(12,6))
plt.plot(df['Close'])

plt.title("Tesla Closing Price Over Time")
plt.xlabel("Date")
plt.ylabel("Closing Price")
plt.show()

#Chart 2
plt.figure(figsize=(12,6))
plt.plot(df['Volume'])

plt.title("Tesla Trading Volume Over Time")
plt.xlabel("Date")
plt.ylabel("Volume")
plt.show()

#Chart 3
df['MA20'] = df['Close'].rolling(window=20).mean()
df['MA50'] = df['Close'].rolling(window=50).mean()
df['MA100'] = df['Close'].rolling(window=100).mean()

plt.figure(figsize=(14,6))

plt.plot(df['Close'], label='Close Price')
plt.plot(df['MA20'], label='20-Day MA')
plt.plot(df['MA50'], label='50-Day MA')
plt.plot(df['MA100'], label='100-Day MA')

plt.title("Tesla Stock Price with Moving Averages")
plt.xlabel("Date")
plt.ylabel("Price")

plt.legend()
plt.show()

#Chart 4
df['Daily_Return'] = df['Close'].pct_change()

plt.figure(figsize=(12,6))
plt.plot(df['Daily_Return'])

plt.title("Tesla Daily Returns")
plt.xlabel("Date")
plt.ylabel("Return")
plt.show()

#Chart 5
plt.figure(figsize=(10,6))

sns.histplot(
    df['Daily_Return'].dropna(),
    bins=50,
    kde=True
)

plt.title("Distribution of Daily Returns")
plt.show()

#Chart 6
plt.figure(figsize=(10,8))

sns.heatmap(
    df.corr(numeric_only=True),
    annot=True,
    cmap='coolwarm'
)

plt.title("Feature Correlation Heatmap")

plt.show()

plt.figure(figsize=(10,6))

sns.boxplot(x=df['Close'])

plt.title("Boxplot of Tesla Closing Price")

plt.show()


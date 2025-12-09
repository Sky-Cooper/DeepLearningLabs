import numpy as np
import pandas as pd
import yfinance as yf
import streamlit as st
import matplotlib.pyplot as plt
from sklearn.preprocessing import MinMaxScaler
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, LSTM, Dropout

# --- Page Configuration ---
st.set_page_config(page_title="Stock Future Forecaster", layout="wide")
st.title("📈 Stock Price: Future Forecasting (Recursive)")

# --- Sidebar Inputs ---
st.sidebar.header("User Input")
stock_ticker = st.sidebar.text_input("Enter Stock Ticker", "AAPL")
start_date = st.sidebar.date_input("Start Date", value=pd.to_datetime("2015-01-01"))
end_date = st.sidebar.date_input("End Date", value=pd.to_datetime("today"))
forecast_days = st.sidebar.slider(
    "Days to Predict into Future", min_value=1, max_value=30, value=7
)


# --- Data Loading (Cached) ---
@st.cache_data
def load_data(ticker, start, end):
    try:
        data = yf.download(ticker, start=start, end=end)
        if data.empty:
            return None
        data.reset_index(inplace=True)
        return data
    except Exception as e:
        return None


data_load_state = st.text("Loading data...")
df = load_data(stock_ticker, start_date, end_date)
data_load_state.text("Loading data... done!")

if df is None or df.empty:
    st.error("Error: No data found.")
    st.stop()

# --- Data Cleaning (Keep previous upgrade) ---
df.dropna(inplace=True)
df["Date"] = pd.to_datetime(df["Date"])
df = df[df["Date"].dt.dayofweek < 5]  # Remove weekends

# --- Raw Data Visualization ---
st.subheader(f"History for {stock_ticker}")
fig = plt.figure(figsize=(12, 6))
plt.plot(df["Date"], df["Close"], label="Close Price")
plt.legend()
st.pyplot(fig)

# --- Preprocessing ---
if len(df) < 200:
    st.error("Not enough data. Choose earlier start date.")
    st.stop()

data_training = pd.DataFrame(df["Close"][0 : int(len(df) * 0.80)])
data_testing = pd.DataFrame(df["Close"][int(len(df) * 0.80) : len(df)])

scaler = MinMaxScaler(feature_range=(0, 1))
data_training_array = scaler.fit_transform(data_training)

x_train = []
y_train = []
look_back = 100

for i in range(look_back, data_training_array.shape[0]):
    x_train.append(data_training_array[i - look_back : i])
    y_train.append(data_training_array[i, 0])

x_train, y_train = np.array(x_train), np.array(y_train)

# --- Model & Forecast ---
if st.button("Train Model & Forecast Future"):
    with st.spinner("Training Model..."):

        # 1. Train Model
        model = Sequential()
        model.add(
            LSTM(
                units=50,
                activation="relu",
                return_sequences=True,
                input_shape=(x_train.shape[1], 1),
            )
        )
        model.add(Dropout(0.2))
        model.add(LSTM(units=60, activation="relu", return_sequences=True))
        model.add(Dropout(0.3))
        model.add(LSTM(units=80, activation="relu", return_sequences=True))
        model.add(Dropout(0.4))
        model.add(LSTM(units=120, activation="relu"))
        model.add(Dropout(0.5))
        model.add(Dense(units=1))

        model.compile(optimizer="adam", loss="mean_squared_error")
        model.fit(x_train, y_train, epochs=10, batch_size=32, verbose=0)

        # 2. Standard Test Evaluation (Optional, but good to check accuracy)
        past_100_days = data_training.tail(look_back)
        final_df = pd.concat([past_100_days, data_testing], ignore_index=True)
        input_data = scaler.fit_transform(final_df)

        # --- FUTURE FORECASTING LOGIC ---
        st.subheader(f"Forecasting Next {forecast_days} Days")

        # Get the very last 100 days of data from the WHOLE dataset
        # We need this to start predicting tomorrow
        last_100_days_scaled = scaler.transform(
            df["Close"].tail(look_back).values.reshape(-1, 1)
        )

        # Prepare the list to hold predictions
        future_predictions = []

        # Create a current batch to feed into the loop
        # Shape needs to be (1, 100, 1) -> (Batch_size, Time_steps, Features)
        curr_batch = last_100_days_scaled.reshape(1, look_back, 1)

        for i in range(forecast_days):
            # Predict 1 step ahead
            pred = model.predict(curr_batch)[0]

            # Save the prediction
            future_predictions.append(pred[0])

            # Update the batch to include the new prediction
            # We remove the first element (index 0) and add the new prediction at the end
            # Creates a rolling window
            new_val = np.array([[pred[0]]])  # Shape (1, 1)

            # Reshape curr_batch to (100, 1) to append, then reshape back
            curr_batch_squeezed = curr_batch.reshape(look_back, 1)

            # Drop first, append new
            new_batch = np.append(curr_batch_squeezed[1:], new_val)

            # Reshape back to (1, 100, 1) for the next loop iteration
            curr_batch = new_batch.reshape(1, look_back, 1)

        # Inverse Scale the predictions to get real prices
        future_predictions = np.array(future_predictions).reshape(-1, 1)
        future_predictions = scaler.inverse_transform(future_predictions)

        # Create Future Dates
        last_date = df["Date"].iloc[-1]
        future_dates = pd.date_range(
            start=last_date + pd.Timedelta(days=1), periods=forecast_days
        )

        # --- Plotting Future ---
        fig3 = plt.figure(figsize=(12, 6))

        # Plot last 100 days of REAL data for context
        plt.plot(
            df["Date"].tail(50),
            df["Close"].tail(50),
            label="Historical Data (Last 50 days)",
            color="blue",
        )

        # Plot Future
        plt.plot(
            future_dates,
            future_predictions,
            label="Future Prediction",
            color="red",
            linestyle="dashed",
            marker="o",
        )

        plt.xlabel("Date")
        plt.ylabel("Price")
        plt.title(f"Stock Price Forecast for next {forecast_days} Days")
        plt.legend()
        st.pyplot(fig3)

        # Show table of values
        st.write("Predicted Values:")
        forecast_df = pd.DataFrame(
            {"Date": future_dates, "Predicted Price": future_predictions.flatten()}
        )
        st.dataframe(forecast_df)

        st.success("Future Forecasting Complete!")

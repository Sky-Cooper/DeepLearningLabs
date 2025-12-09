import numpy as np
import pandas as pd
import yfinance as yf
import streamlit as st
import matplotlib.pyplot as plt
from sklearn.preprocessing import MinMaxScaler
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, LSTM, Dropout

# --- Page Configuration ---
st.set_page_config(page_title="Stock Predictor", layout="wide")
st.title("📈 Stock Price Prediction using LSTM")

# --- Sidebar Inputs ---
st.sidebar.header("User Input")
stock_ticker = st.sidebar.text_input("Enter Stock Ticker", "AAPL")
start_date = st.sidebar.date_input("Start Date", value=pd.to_datetime("2015-01-01"))
end_date = st.sidebar.date_input("End Date", value=pd.to_datetime("today"))


# --- Data Loading (Cached) ---
@st.cache_data
def load_data(ticker, start, end):
    try:
        # Download data
        data = yf.download(ticker, start=start, end=end)

        # Check if data is empty (Fixes the "0 sample(s)" error)
        if data.empty:
            return None

        data.reset_index(inplace=True)
        return data
    except Exception as e:
        return None


data_load_state = st.text("Loading data...")
df = load_data(stock_ticker, start_date, end_date)
data_load_state.text("Loading data... done!")

# --- ERROR CHECK: Stop if no data found ---
if df is None or df.empty:
    st.error(
        f"Error: No data found for ticker '{stock_ticker}'. Check the ticker symbol or date range."
    )
    st.stop()

# --- Raw Data Visualization ---
st.subheader(f"Raw Data for {stock_ticker}")
st.write(df.tail())

st.subheader("Closing Price vs Time Chart")
fig = plt.figure(figsize=(12, 6))
plt.plot(df["Date"], df["Close"], label="Close Price")
plt.xlabel("Date")
plt.ylabel("Price")
plt.legend()
st.pyplot(fig)

# --- Data Preprocessing ---
st.subheader("Model Training & Prediction")

# ERROR CHECK: Ensure we have enough data
if len(df) < 200:
    st.error(
        "Not enough data points to train the model. Please choose an earlier Start Date."
    )
    st.stop()

# Split data into training (80%) and testing (20%)
data_training = pd.DataFrame(df["Close"][0 : int(len(df) * 0.80)])
data_testing = pd.DataFrame(df["Close"][int(len(df) * 0.80) : len(df)])

# Scaling the data (LSTMs are sensitive to scale)
scaler = MinMaxScaler(feature_range=(0, 1))
data_training_array = scaler.fit_transform(data_training)

# Splitting data into x_train and y_train
x_train = []
y_train = []
look_back = 100  # Days to look back

for i in range(look_back, data_training_array.shape[0]):
    x_train.append(data_training_array[i - look_back : i])
    y_train.append(data_training_array[i, 0])

x_train, y_train = np.array(x_train), np.array(y_train)

# --- LSTM Model Building ---
# Only train if the user clicks the button (to save resources)
if st.button("Train Model & Predict"):
    with st.spinner("Training LSTM Model... This may take a minute."):

        # Build Model
        model = Sequential()

        # Layer 1
        model.add(
            LSTM(
                units=50,
                activation="relu",
                return_sequences=True,
                input_shape=(x_train.shape[1], 1),
            )
        )
        model.add(Dropout(0.2))

        # Layer 2
        model.add(LSTM(units=60, activation="relu", return_sequences=True))
        model.add(Dropout(0.3))

        # Layer 3
        model.add(LSTM(units=80, activation="relu", return_sequences=True))
        model.add(Dropout(0.4))

        # Layer 4
        model.add(LSTM(units=120, activation="relu"))
        model.add(Dropout(0.5))

        # Output Layer
        model.add(Dense(units=1))

        model.compile(optimizer="adam", loss="mean_squared_error")
        model.fit(x_train, y_train, epochs=10, batch_size=32, verbose=0)

        # --- Testing Phase ---
        past_100_days = data_training.tail(look_back)
        final_df = pd.concat([past_100_days, data_testing], ignore_index=True)
        input_data = scaler.fit_transform(final_df)

        x_test = []
        y_test = []

        for i in range(look_back, input_data.shape[0]):
            x_test.append(input_data[i - look_back : i])
            y_test.append(input_data[i, 0])

        x_test, y_test = np.array(x_test), np.array(y_test)

        # Predictions
        y_predicted = model.predict(x_test)

        # Inverse Scaling (to get back to original price values)
        scale_factor = 1 / scaler.scale_[0]
        y_predicted = y_predicted * scale_factor
        y_test = y_test * scale_factor

        # --- Plotting Predictions ---
        st.subheader("Predictions vs Original")
        fig2 = plt.figure(figsize=(12, 6))
        plt.plot(y_test, "b", label="Original Price")
        plt.plot(y_predicted, "r", label="Predicted Price")
        plt.xlabel("Time")
        plt.ylabel("Price")
        plt.legend()
        st.pyplot(fig2)

        st.success("Prediction Complete!")

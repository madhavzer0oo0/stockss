import streamlit as st
import pandas as pd
import pickle
import matplotlib.pyplot as plt
import numpy as np
from keras.models import load_model


model=load_model('lstm_model.h5')
with open('scaler.pkl','rb') as f:
    scaler=pickle.load(f)


st.title("Stck Price Prediction")

st.write("Enter the stock data for prediction")

upload_file=st.file_uploader("upload csv",type=['csv'])

if upload_file is not None:
    df=pd.read_csv(upload_file)
    st.write(df)

    if "Close" not in df.columns:
        st.error("CSV must contain a 'Close' column.")
    else:
        # ------------------------------
        # Preprocess
        # ------------------------------
        data = df["Close"].values.reshape(-1, 1)
        scaled_data = scaler.transform(data)

        # Create sequences (same window size used during training)
        time_step = 60
        X, y = [], []
        for i in range(time_step, len(scaled_data)):
            X.append(scaled_data[i-time_step:i, 0])
            y.append(scaled_data[i, 0])

        X, y = np.array(X), np.array(y)
        X = np.reshape(X, (X.shape[0], X.shape[1], 1))

        # ------------------------------
        # Prediction
        # ------------------------------
        predictions = model.predict(X)
        predictions = scaler.inverse_transform(predictions.reshape(-1, 1))
        actual_prices = scaler.inverse_transform(y.reshape(-1, 1))

        # ------------------------------
        # Plot
        # ------------------------------
        st.subheader("📊 Actual vs Predicted Prices")
        fig, ax = plt.subplots(figsize=(10, 5))
        ax.plot(actual_prices, label="Actual Price", color="blue")
        ax.plot(predictions, label="Predicted Price", color="orange")
        ax.set_xlabel("Time")
        ax.set_ylabel("Price")
        ax.legend()
        st.pyplot(fig)

        # ------------------------------
        # Accuracy (R² Score)
        # ------------------------------
        from sklearn.metrics import r2_score
        score = r2_score(actual_prices, predictions)
        st.subheader("📌 Model Accuracy")
        st.write(f"R² Score: **{score*100:.2f}%**")
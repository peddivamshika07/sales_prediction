
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import os
import pickle

from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score

# Page configuration
st.set_page_config(
    page_title="Sales Prediction System",
    page_icon="📊",
    layout="wide"
)

# Title
st.title("📊 Sales Prediction and Forecasting System")
st.write("Predict future sales using Machine Learning")

# Load dataset
st.sidebar.header("Upload Sales Dataset")

uploaded_file = st.sidebar.file_uploader(
    "Upload CSV file",
    type=["csv"]
)

if uploaded_file is not None:
    df = pd.read_csv(uploaded_file)
else:
    df = pd.read_csv("data/sales.csv")

# Validate dataset
if not {"Date", "Sales"}.issubset(df.columns):
    st.error("Dataset must contain Date and Sales columns.")
    st.stop()

df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
df["Sales"] = pd.to_numeric(df["Sales"], errors="coerce")
df = df.dropna(subset=["Date", "Sales"])
df = df.sort_values("Date").reset_index(drop=True)

if len(df) < 3:
    st.error("Please provide at least 3 valid sales records.")
    st.stop()

# Display dataset
st.subheader("Sales Dataset")
st.dataframe(df, use_container_width=True)

# Statistics
st.subheader("Sales Overview")

col1, col2, col3 = st.columns(3)

col1.metric("Total Sales", f"₹{df['Sales'].sum():,.0f}")
col2.metric("Average Sales", f"₹{df['Sales'].mean():,.0f}")
col3.metric("Highest Sales", f"₹{df['Sales'].max():,.0f}")

# Sales visualization
st.subheader("Historical Sales Trend")

fig, ax = plt.subplots(figsize=(10, 4))
ax.plot(df["Date"], df["Sales"], marker="o")
ax.set_xlabel("Date")
ax.set_ylabel("Sales")
ax.set_title("Monthly Sales Trend")
ax.grid(True)

st.pyplot(fig)
plt.close(fig)

# Machine Learning model
st.subheader("Sales Prediction")

df["Time"] = np.arange(len(df))

X = df[["Time"]]
y = df["Sales"]

model = LinearRegression()
model.fit(X, y)

# Save model
os.makedirs("models", exist_ok=True)

with open("models/model.pkl", "wb") as file:
    pickle.dump(model, file)

# Model performance
predictions = model.predict(X)

mae = mean_absolute_error(y, predictions)
r2 = r2_score(y, predictions)

col1, col2 = st.columns(2)
col1.metric("Mean Absolute Error", f"{mae:.2f}")
col2.metric("R2 Score", f"{r2:.3f}")

# Future prediction
st.subheader("Predict Future Sales")

months = st.slider(
    "Select number of future months",
    min_value=1,
    max_value=12,
    value=3
)

future_time = np.arange(
    len(df),
    len(df) + months
).reshape(-1, 1)

future_sales = model.predict(future_time)

future_dates = pd.date_range(
    start=df["Date"].max() + pd.DateOffset(months=1),
    periods=months,
    freq="MS"
)

result = pd.DataFrame({
    "Date": future_dates,
    "Predicted Sales": np.maximum(future_sales, 0)
})

st.dataframe(result, use_container_width=True)

# Prediction graph
fig2, ax2 = plt.subplots(figsize=(10, 4))

ax2.plot(
    df["Date"],
    df["Sales"],
    marker="o",
    label="Actual Sales"
)

ax2.plot(
    future_dates,
    result["Predicted Sales"],
    marker="o",
    linestyle="--",
    label="Predicted Sales"
)

ax2.set_title("Actual vs Future Predicted Sales")
ax2.set_xlabel("Date")
ax2.set_ylabel("Sales")
ax2.legend()
ax2.grid(True)

st.pyplot(fig2)
plt.close(fig2)

# Download predictions
csv = result.to_csv(index=False).encode("utf-8")

st.download_button(
    "Download Predictions",
    data=csv,
    file_name="sales_predictions.csv",
    mime="text/csv"
)

st.success("Sales prediction completed successfully!")

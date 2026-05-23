import streamlit as st
import pandas as pd
import joblib
import matplotlib.pyplot as plt

# Page config
st.set_page_config(
    page_title="Sales Forecasting Dashboard",
    layout="wide"
)

# Title
st.title("📈 Sales Forecasting Dashboard")

# Load model
model = joblib.load("models/xgboost_model.pkl")

# Load dataset
df = pd.read_csv("data/cleaned_data.csv")

# Sidebar filters
st.sidebar.header("Filters")

selected_store = st.sidebar.selectbox(
    "Select Store",
    sorted(df["Store"].unique())
)

# Filter data
filtered_df = df[df["Store"] == selected_store]

# Dataset overview
st.subheader("Dataset Overview")

st.write(filtered_df.head())

# KPI
total_sales = filtered_df["Weekly_Sales"].sum()

st.metric(
    label="Total Weekly Sales",
    value=f"${total_sales:,.0f}"
)

# Sales trend chart
st.subheader("Sales Trend")

sales_trend = filtered_df.groupby(
    "Date"
)["Weekly_Sales"].sum()

fig, ax = plt.subplots(figsize=(12,6))

ax.plot(
    sales_trend.index,
    sales_trend.values
)

ax.set_title(
    f"Store {selected_store} Weekly Sales Trend"
)

ax.set_xlabel("Date")
ax.set_ylabel("Sales")

plt.xticks(rotation=45)

st.pyplot(fig)

# Prediction section
st.subheader("Sales Prediction")

# Latest row
latest_row = filtered_df.sort_values(
    by="Date"
).iloc[-1:].copy()

# Encode type
latest_row["Type"] = latest_row["Type"].map({
    "A": 1,
    "B": 2,
    "C": 3
})

# Convert date
latest_row["Date"] = pd.to_datetime(
    latest_row["Date"]
)

# Feature engineering
latest_row["Year"] = latest_row["Date"].dt.year
latest_row["Month"] = latest_row["Date"].dt.month
latest_row["Week"] = latest_row["Date"].dt.isocalendar().week

# Lag features
latest_row["Lag_1"] = latest_row["Weekly_Sales"]
latest_row["Lag_4"] = latest_row["Weekly_Sales"]
latest_row["Rolling_Mean_4"] = latest_row["Weekly_Sales"]

# Features
features = [
    "Store",
    "Dept",
    "IsHoliday",
    "Temperature",
    "Fuel_Price",
    "CPI",
    "Unemployment",
    "Size",
    "Type",
    "Year",
    "Month",
    "Week",
    "Lag_1",
    "Lag_4",
    "Rolling_Mean_4"
]

# Predict button
if st.button("Predict Next Week Sales"):

    prediction = model.predict(
        latest_row[features]
    )

    st.success(
        f"Predicted Weekly Sales: ${prediction[0]:,.2f}"
    )

# Feature importance
st.subheader("Feature Importance")

importance_df = pd.DataFrame({
    "Feature": features,
    "Importance": model.feature_importances_
})

importance_df = importance_df.sort_values(
    by="Importance",
    ascending=False
)

fig2, ax2 = plt.subplots(figsize=(10,6))

ax2.bar(
    importance_df["Feature"],
    importance_df["Importance"]
)

ax2.set_title("XGBoost Feature Importance")

plt.xticks(rotation=45)

st.pyplot(fig2)
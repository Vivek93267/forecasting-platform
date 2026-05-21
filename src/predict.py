import pandas as pd
import joblib

# Load saved model
model = joblib.load("models/xgboost_model.pkl")

print("Model loaded successfully.")

# Load dataset
df = pd.read_csv("data/cleaned_data.csv")

# Encode Type
df["Type"] = df["Type"].map({
    "A": 1,
    "B": 2,
    "C": 3
})

# Convert date
df["Date"] = pd.to_datetime(df["Date"])

# Feature engineering
df["Year"] = df["Date"].dt.year
df["Month"] = df["Date"].dt.month
df["Week"] = df["Date"].dt.isocalendar().week

# Sort data
df = df.sort_values(by=["Store", "Dept", "Date"])

# Lag features
df["Lag_1"] = df.groupby(
    ["Store", "Dept"]
)["Weekly_Sales"].shift(1)

df["Lag_4"] = df.groupby(
    ["Store", "Dept"]
)["Weekly_Sales"].shift(4)

# Rolling average
df["Rolling_Mean_4"] = df.groupby(
    ["Store", "Dept"]
)["Weekly_Sales"].transform(
    lambda x: x.shift(1).rolling(window=4).mean()
)

# Remove NaNs
df = df.dropna()

# Feature list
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

# Take sample row
sample = df[features].iloc[[0]]

# Predict
prediction = model.predict(sample)

print("\nPredicted Weekly Sales:")
print(prediction[0])
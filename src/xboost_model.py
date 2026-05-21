import joblib 
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error

from xgboost import XGBRegressor

# Load dataset
df = pd.read_csv("data/cleaned_data.csv")

# Encode store type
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

# Sort data properly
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

# Remove rows with NaN values
df = df.dropna()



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

X = df[features]
y = df["Weekly_Sales"]

# Train test split
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# XGBoost model
model = XGBRegressor(
    n_estimators=400,
    learning_rate=0.08,
    max_depth=14,
    subsample=0.8,
    colsample_bytree=0.8,
    random_state=42
)
# Train
model.fit(X_train, y_train)

# Predict
predictions = model.predict(X_test)

# Evaluate
mae = mean_absolute_error(y_test, predictions)

print("\nXGBoost Training Complete")

print(f"\nMean Absolute Error: {mae:.2f}")

import matplotlib.pyplot as plt

# Create feature importance dataframe
importance_df = pd.DataFrame({
    "Feature": features,
    "Importance": model.feature_importances_
})

# Sort values
importance_df = importance_df.sort_values(
    by="Importance",
    ascending=False
)

print("\nFeature Importance:")
print(importance_df)


joblib.dump(model, "models/xgboost_model.pkl")

print("\nModel saved successfully.")
# Plot feature importance
plt.figure(figsize=(10,6))

plt.bar(
    importance_df["Feature"],
    importance_df["Importance"]
)

plt.title("Feature Importance")

plt.xlabel("Features")
plt.ylabel("Importance Score")

plt.xticks(rotation=45)

plt.show()

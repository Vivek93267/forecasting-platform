import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error
import matplotlib.pyplot as plt
# Load cleaned dataset
df = pd.read_csv("data/cleaned_data.csv")

# Convert categorical columns
df["Type"] = df["Type"].map({
    "A": 1,
    "B": 2,
    "C": 3
})

# Convert date
df["Date"] = pd.to_datetime(df["Date"])

# Create date features
df["Year"] = df["Date"].dt.year
df["Month"] = df["Date"].dt.month
df["Week"] = df["Date"].dt.isocalendar().week

# Select features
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
    "Week"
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

# Train model
model = RandomForestRegressor(
    n_estimators=50,
    random_state=42
)

model.fit(X_train, y_train)

# Predictions
predictions = model.predict(X_test)

# Evaluate
mae = mean_absolute_error(y_test, predictions)

print("\nModel Training Complete")

print(f"\nMean Absolute Error: {mae:.2f}")

comparison_df = pd.DataFrame({
    "Actual": y_test.values,
    "Predicted": predictions
})

# Take sample for visualization
sample_df = comparison_df.head(100)

# Plot
plt.figure(figsize=(14,6))

plt.plot(sample_df["Actual"].values, label="Actual Sales")
plt.plot(sample_df["Predicted"].values, label="Predicted Sales")

plt.title("Actual vs Predicted Sales")
plt.xlabel("Sample Records")
plt.ylabel("Weekly Sales")

plt.legend()

plt.show()
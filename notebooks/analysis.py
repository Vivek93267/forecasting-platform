import pandas as pd
import matplotlib.pyplot as plt

# Load cleaned data
df = pd.read_csv("data/cleaned_data.csv")

# Convert date column
df["Date"] = pd.to_datetime(df["Date"])

# Group by date
sales_trend = df.groupby("Date")["Weekly_Sales"].sum()

# Create plot
plt.figure(figsize=(14,6))

plt.plot(sales_trend)

# Labels
plt.title("Total Weekly Sales Over Time")
plt.xlabel("Date")
plt.ylabel("Weekly Sales")

# Improve layout
plt.xticks(rotation=45)

# Show graph
plt.show()
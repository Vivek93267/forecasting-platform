import pandas as pd

# Load datasets
train_df = pd.read_csv("data/train.csv")
features_df = pd.read_csv("data/features.csv")
stores_df = pd.read_csv("data/stores.csv")

merged_df = pd.merge(train_df, 
                     features_df, 
                     on = ["Store", "Date","IsHoliday"],
                     how = "left"
                    )
final_df = pd.merge(merged_df,
                    stores_df,
                    on = ["Store"],
                    how = "left"
                    )

markdown_cols = [
    "MarkDown1",
    "MarkDown2",
    "MarkDown3",
    "MarkDown4",
    "MarkDown5"
]

final_df[markdown_cols] = final_df[markdown_cols].fillna(0)
final_df["Date"] = pd.to_datetime(final_df["Date"])

final_df = final_df.drop_duplicates()

print("\nFINAL SHAPE AFTER CLEANING:")
print(final_df.shape)

print("\nMISSING VALUES AFTER CLEANING:")
print(final_df.isnull().sum())

# Save cleaned dataset
final_df.to_csv("data/cleaned_data.csv", index=False)

print("\nCleaned dataset saved successfully.")
import pandas as pd
from pathlib import Path

from src.macro_analysis import build_macro_features


# Load the existing point-in-time dataset
point_in_time_df = pd.read_csv(
    "data/processed/point_in_time_data.csv",
    parse_dates=["Date"]
)


# MILESTONE 2D.1 — MACROECONOMIC FEATURES

macro_features = build_macro_features(
    point_in_time_df
)


print("\n Macroeconomic Feature Engineering")

print("\n Dataset Shape:")
print(macro_features.shape)

print("\n Column Names:")
print(macro_features.columns.tolist())

print("\n First Five Rows:")
print(macro_features.head().to_string(index=False))

print("\n Last Five Rows:")
print(macro_features.tail().to_string(index=False))

print("\n Missing Values:")
print(macro_features.isna().sum())

print("\n Feature Summary:")
print(
    macro_features.drop(columns="Date")
    .describe()
    .round(4)
    .to_string()
)

print("\n Duplicate Dates:")
print(macro_features["Date"].duplicated().sum())


# Save the macroeconomic features
output_path = Path(
    "data/processed/macro_features.csv"
)

output_path.parent.mkdir(
    parents=True,
    exist_ok=True
)

macro_features.to_csv(
    output_path,
    index=False
)

print("\n Macroeconomic features saved to:", output_path)
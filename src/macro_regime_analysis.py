import pandas as pd
from pathlib import Path


# ==========================================
# 1. Load macroeconomic features
# ==========================================

file_path = Path("data/processed/macro_features.csv")

df = pd.read_csv(file_path)

df["Date"] = pd.to_datetime(df["Date"])

df = df.sort_values("Date").reset_index(drop=True)


# ==========================================
# 2. Create regime classification function
# ==========================================

def classify_macro_regimes(df, lookback=63, threshold=0.10):

    regime_df = df.copy()

    # Calculate changes in macroeconomic growth rates
    regime_df["GDP_Momentum_PP"] = (
        regime_df["GDP_Nominal_YoY_Pct"].diff(lookback)
    )

    regime_df["Inflation_Momentum_PP"] = (
        regime_df["CPI_YoY_Pct"].diff(lookback)
    )

    # Identify economic growth direction
    growth_up = regime_df["GDP_Momentum_PP"] > threshold

    growth_down = regime_df["GDP_Momentum_PP"] < -threshold

    # Identify inflation direction
    inflation_up = (
        regime_df["Inflation_Momentum_PP"] > threshold
    )

    inflation_down = (
        regime_df["Inflation_Momentum_PP"] < -threshold
    )

    # Identify observations with sufficient data
    valid_data = (
        regime_df["GDP_Momentum_PP"].notna()
        & regime_df["Inflation_Momentum_PP"].notna()
    )

    # Initialise regime classifications
    regime_df["Macro_Regime"] = "Insufficient Data"

    regime_df.loc[
        valid_data, "Macro_Regime"
    ] = "Mixed or Flat"

    # Goldilocks
    regime_df.loc[
        growth_up & inflation_down,
        "Macro_Regime"
    ] = "Goldilocks"

    # Overheating
    regime_df.loc[
        growth_up & inflation_up,
        "Macro_Regime"
    ] = "Overheating"

    # Stagflation
    regime_df.loc[
        growth_down & inflation_up,
        "Macro_Regime"
    ] = "Stagflation"

    # Disinflationary slowdown
    regime_df.loc[
        growth_down & inflation_down,
        "Macro_Regime"
    ] = "Disinflationary Slowdown"

    return regime_df


# ==========================================
# 3. Run regime classification
# ==========================================

regime_df = classify_macro_regimes(df)


# ==========================================
# 4. Produce regime summary
# ==========================================

regime_counts = regime_df["Macro_Regime"].value_counts()

regime_percentage = (
    regime_counts / len(regime_df)
) * 100

regime_summary = pd.DataFrame({
    "Trading_Days": regime_counts,
    "Percentage": regime_percentage.round(2)
})


# ==========================================
# 5. Display results
# ==========================================

print("\nDataset Shape:")
print(regime_df.shape)

print("\nNew Features:")
print(regime_df.columns.tolist())

print("\nRegime Distribution:")
print(regime_summary)

print("\nMost Recent Observations:")

display_columns = [
    "Date",
    "GDP_Nominal_YoY_Pct",
    "CPI_YoY_Pct",
    "GDP_Momentum_PP",
    "Inflation_Momentum_PP",
    "Macro_Regime"
]

print(
    regime_df[display_columns]
    .tail(10)
    .to_string(index=False)
)

print("\nFirst Classified Observation:")

classified_data = regime_df[
    ~regime_df["Macro_Regime"].isin(
        ["Insufficient Data", "Mixed or Flat"]
    )
]

print(classified_data[display_columns].head(1))

print("\nDuplicate Dates:")
print(regime_df["Date"].duplicated().sum())


# ==========================================
# 6. Save regime dataset
# ==========================================

output_path = Path("data/processed/macro_regimes.csv")

regime_df.to_csv(output_path, index=False)

print(f"\nMacro regime dataset saved to: {output_path}")
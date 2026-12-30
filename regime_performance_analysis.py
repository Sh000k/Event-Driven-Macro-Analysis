import pandas as pd
import numpy as np
from pathlib import Path


# ==========================================
# 1. Load datasets
# ==========================================

processed_dir = Path("data/processed")

market_df = pd.read_csv(
    processed_dir / "market_returns.csv"
)

regime_df = pd.read_csv(
    processed_dir / "macro_regimes.csv"
)

market_df["Date"] = pd.to_datetime(market_df["Date"])
regime_df["Date"] = pd.to_datetime(regime_df["Date"])

market_df = market_df.sort_values("Date")
regime_df = regime_df.sort_values("Date")


# ==========================================
# 2. Select daily return columns
# ==========================================

return_columns = [
    column for column in market_df.columns
    if column.endswith("_Daily_Return")
]

print("\nAsset Return Columns:")
print(return_columns)


# ==========================================
# 3. Merge datasets and validate alignment
# ==========================================

merged_df = pd.merge(
    market_df[["Date"] + return_columns],
    regime_df[["Date", "Macro_Regime"]],
    on="Date",
    how="outer",
    validate="one_to_one",
    indicator=True
)

print("\nMerge Validation:")
print(merged_df["_merge"].value_counts())

if not merged_df["_merge"].eq("both").all():

    raise ValueError(
        "Market and macroeconomic dates do not match."
    )

merged_df = merged_df.drop(columns="_merge")

merged_df = (
    merged_df.sort_values("Date")
    .reset_index(drop=True)
)


# ==========================================
# 4. Create previous-day regime
# ==========================================

merged_df["Previous_Day_Regime"] = (
    merged_df["Macro_Regime"].shift(1)
)


# ==========================================
# 5. Define regime order
# ==========================================

regimes = [
    "Goldilocks",
    "Overheating",
    "Stagflation",
    "Disinflationary Slowdown",
    "Mixed or Flat"
]


# ==========================================
# 6. Calculate conditional performance
# ==========================================

def calculate_regime_performance(df, regime_column):

    analysis_df = df[
        df[regime_column].isin(regimes)
    ].copy()

    # Restructure returns into long format
    long_df = analysis_df.melt(
        id_vars=["Date", regime_column],
        value_vars=return_columns,
        var_name="Asset",
        value_name="Daily_Return"
    )

    long_df = long_df.rename(
        columns={regime_column: "Regime"}
    )

    long_df["Asset"] = long_df["Asset"].str.replace(
        "_Daily_Return", "", regex=False
    )

    # Remove only missing return observations
    long_df = long_df.dropna(
        subset=["Daily_Return"]
    )

    # Calculate statistics
    summary = (
        long_df.groupby(["Regime", "Asset"])
        ["Daily_Return"]
        .agg(
            Observations="count",
            Mean_Daily_Return="mean",
            Median_Daily_Return="median",
            Daily_Volatility="std",
            Minimum_Return="min",
            Maximum_Return="max",
            P05_Return=lambda x: x.quantile(0.05),
            Positive_Days_Pct=lambda x: (
                (x > 0).mean() * 100
            )
        )
        .reset_index()
    )

    # Calculate annualised statistics
    summary["Annualised_Arithmetic_Return"] = (
        summary["Mean_Daily_Return"] * 252
    )

    summary["Annualised_Volatility"] = (
        summary["Daily_Volatility"] * np.sqrt(252)
    )

    # Return relative to volatility
    summary["Return_Volatility_Ratio"] = (
        summary["Annualised_Arithmetic_Return"]
        / summary["Annualised_Volatility"].where(
            summary["Annualised_Volatility"] > 0
        )
    )

    return summary


# ==========================================
# 7. Run both analyses
# ==========================================

same_day_summary = calculate_regime_performance(
    merged_df,
    "Macro_Regime"
)

lagged_summary = calculate_regime_performance(
    merged_df,
    "Previous_Day_Regime"
)


# ==========================================
# 8. Calculate distinct regime episodes
# ==========================================

regime_labels = merged_df["Previous_Day_Regime"].fillna(
    "Unavailable"
)

episode_start = regime_labels.ne(
    regime_labels.shift(1)
)

episode_counts = (
    regime_labels[episode_start]
    .value_counts()
)

lagged_summary["Regime_Episodes"] = (
    lagged_summary["Regime"].map(episode_counts)
)


# ==========================================
# 9. Create comparison tables
# ==========================================

return_table = lagged_summary.pivot(
    index="Regime",
    columns="Asset",
    values="Annualised_Arithmetic_Return"
).reindex(regimes)

volatility_table = lagged_summary.pivot(
    index="Regime",
    columns="Asset",
    values="Annualised_Volatility"
).reindex(regimes)

risk_adjusted_table = lagged_summary.pivot(
    index="Regime",
    columns="Asset",
    values="Return_Volatility_Ratio"
).reindex(regimes)

positive_days_table = lagged_summary.pivot(
    index="Regime",
    columns="Asset",
    values="Positive_Days_Pct"
).reindex(regimes)


# ==========================================
# 10. Display results
# ==========================================

print("\nMerged Dataset Shape:")
print(merged_df.shape)

print("\nPrevious-Day Regime Distribution:")
print(merged_df["Previous_Day_Regime"].value_counts())

print("\nDistinct Regime Episodes:")
print(episode_counts)

print("\nAnnualised Arithmetic Returns (%):")
print(return_table.round(2))

print("\nAnnualised Volatility (%):")
print(volatility_table.round(2))

print("\nReturn-to-Volatility Ratios:")
print(risk_adjusted_table.round(2))

print("\nPositive Trading Days (%):")
print(positive_days_table.round(2))


# ==========================================
# 11. Save output files
# ==========================================

merged_df.to_csv(
    processed_dir / "market_regime_data.csv",
    index=False
)

same_day_summary.to_csv(
    processed_dir / "regime_performance_same_day.csv",
    index=False
)

lagged_summary.to_csv(
    processed_dir / "regime_performance_lagged.csv",
    index=False
)

print("\nRegime performance datasets successfully saved.")
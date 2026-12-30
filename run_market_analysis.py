import pandas as pd
from pathlib import Path
import matplotlib.pyplot as plt
import seaborn as sns
from itertools import combinations

from src.market_analysis import (calculate_asset_returns,calculate_period_returns,calculate_annualised_performance,calculate_descriptive_statistics,calculate_rolling_volatility,calculate_drawdowns,calculate_correlation_matrix,calculate_rolling_correlations)


# ==========================================
# LOAD PROCESSED DATA
# ==========================================

point_in_time_df = pd.read_csv(
    "data/processed/point_in_time_data.csv",
    parse_dates=["Date"]
)

assets = [
    "SPY",
    "QQQ",
    "TLT",
    "GLD",
    "USO",
    "UUP"
]


# ==========================================
# FINAL MACRO INFORMATION AGE CHECK
# ==========================================

age_columns = [
    column for column in point_in_time_df.columns
    if column.endswith("_Data_Age")
]

print("\n Macroeconomic Information Age:")
print(
    point_in_time_df[age_columns]
    .agg(["min", "mean", "max"])
    .round(2)
)


# ==========================================
# 2A.1 - DAILY AND CUMULATIVE RETURNS
# ==========================================

market_returns = calculate_asset_returns(
    point_in_time_df,
    assets
)

print("\n Financial Market Returns")

print("\n Dataset Shape:")
print(market_returns.shape)

print("\n First Five Rows:")
print(market_returns.head().to_string(index=False,float_format=lambda x: f"{x:.4f}"))

print("\n Missing Values:")
print(market_returns.isna().sum())

print("\n Final Cumulative Returns:")

for asset in assets:

    cumulative_return = market_returns[
        f"{asset}_Cumulative_Return"
    ].iloc[-1]

    print(f"{asset}: {cumulative_return:.2f}%")


# ==========================================
# SAVE MARKET RETURNS
# ==========================================

output_path = Path(
    "data/processed/market_returns.csv"
)

output_path.parent.mkdir(
    parents=True,
    exist_ok=True
)

market_returns.to_csv(
    output_path,
    index=False
)

print("\n Market returns saved to:", output_path)


# ==========================================
# 2A.2 - WEEKLY AND MONTHLY RETURNS
# ==========================================

weekly_returns = calculate_period_returns(
    point_in_time_df,
    assets,
    "W-FRI"
)

monthly_returns = calculate_period_returns(
    point_in_time_df,
    assets,
    "ME"
)


# Weekly results
print("\n Weekly Market Returns")

print("\n Dataset Shape:", weekly_returns.shape)

print("\n First Five Rows:")
print(
    weekly_returns.head().to_string(
        index=False,
        float_format=lambda x: f"{x:.4f}"
    )
)

print("\n Missing Values:")
print(weekly_returns.isna().sum())


# Monthly results
print("\n Monthly Market Returns")

print("\n Dataset Shape:", monthly_returns.shape)

print("\n First Five Rows:")
print(
    monthly_returns.head().to_string(
        index=False,
        float_format=lambda x: f"{x:.4f}"
    )
)

print("\n Missing Values:")
print(monthly_returns.isna().sum())


# Save processed datasets
weekly_returns.to_csv(
    "data/processed/weekly_returns.csv",
    index=False
)

monthly_returns.to_csv(
    "data/processed/monthly_returns.csv",
    index=False
)

print("\n Weekly and monthly returns saved successfully.")


# ==========================================
# 2A.3 - ANNUALISED PERFORMANCE ANALYSIS
# ==========================================

annualised_summary = calculate_annualised_performance(
    market_returns,
    assets,
    trading_days=252
)

print("\n Annualised Market Performance")

print(
    "\n Dataset Shape:",
    annualised_summary.shape
)

print(
    annualised_summary.to_string(
        index=False,
        float_format=lambda x: f"{x:.4f}"
    )
)

# Save performance summary
annualised_summary.to_csv(
    "data/processed/annualised_performance.csv",
    index=False
)

print("\n Annualised performance saved successfully.")


# ==========================================
# 2B.1 - DESCRIPTIVE STATISTICS
# ==========================================

descriptive_summary = calculate_descriptive_statistics(
    market_returns,
    assets
)

print("\n Market Descriptive Statistics")

print("\n Dataset Shape:", descriptive_summary.shape)

print(
    descriptive_summary.to_string(
        index=False,
        float_format=lambda x: f"{x:.4f}"
    )
)

descriptive_summary.to_csv(
    "data/processed/descriptive_statistics.csv",
    index=False
)


# ==========================================
# 2B.2 - ROLLING VOLATILITY
# ==========================================

rolling_volatility = calculate_rolling_volatility(
    market_returns,
    assets
)

print("\n Rolling Volatility")

print("\n Dataset Shape:", rolling_volatility.shape)

print("\n Last Five Rows:")

print(
    rolling_volatility.tail().to_string(
        index=False,
        float_format=lambda x: f"{x:.4f}"
    )
)

print("\n Missing Values:")
print(rolling_volatility.isna().sum())

rolling_volatility.to_csv(
    "data/processed/rolling_volatility.csv",
    index=False
)


# ==========================================
# 2B.3 - MAXIMUM DRAWDOWN
# ==========================================

drawdown_data, drawdown_summary = calculate_drawdowns(
    market_returns,
    assets
)

print("\n Maximum Drawdown Analysis")

print("\n Daily Drawdown Shape:", drawdown_data.shape)

print("\n Drawdown Summary Shape:", drawdown_summary.shape)

print(
    drawdown_summary.to_string(
        index=False,
        float_format=lambda x: f"{x:.4f}"
    )
)

drawdown_data.to_csv(
    "data/processed/daily_drawdowns.csv",
    index=False
)

drawdown_summary.to_csv(
    "data/processed/drawdown_summary.csv",
    index=False
)

print("\n Market risk analysis saved successfully.")

# ==========================================
# 2C.1 - STATIC CORRELATION MATRICES
# ==========================================

return_datasets = {
    "Daily": market_returns,
    "Weekly": weekly_returns,
    "Monthly": monthly_returns
}

correlation_matrices = {}

for frequency, returns_data in return_datasets.items():

    correlation_matrix, observation_count = (
        calculate_correlation_matrix(
            returns_data,
            assets,
            frequency
        )
    )

    correlation_matrices[frequency] = correlation_matrix

    print(f"\n {frequency} Correlation Matrix")

    print("\n Observations:", observation_count)

    print("\n Matrix Shape:", correlation_matrix.shape)

    print(correlation_matrix.round(4))

    correlation_matrix.to_csv(
        f"data/processed/{frequency.lower()}_correlation_matrix.csv"
    )


# ==========================================
# 2C.2 - ROLLING CORRELATIONS
# ==========================================

rolling_correlations = calculate_rolling_correlations(
    market_returns,
    assets
)

print("\n Rolling Correlations")

print("\n Dataset Shape:", rolling_correlations.shape)

print("\n Missing Values:")
print(rolling_correlations.isna().sum())

rolling_correlations.to_csv(
    "data/processed/rolling_correlations.csv",
    index=False
)


# ==========================================
# CROSS-ASSET CORRELATION SUMMARY
# ==========================================

correlation_summary = []

for asset_1, asset_2 in combinations(assets, 2):

    correlation_summary.append({

        "Asset_1": asset_1,
        "Asset_2": asset_2,

        "Daily": correlation_matrices["Daily"].loc[
            asset_1, asset_2
        ],

        "Weekly": correlation_matrices["Weekly"].loc[
            asset_1, asset_2
        ],

        "Monthly": correlation_matrices["Monthly"].loc[
            asset_1, asset_2
        ],

        "Latest_63D": rolling_correlations[
            f"{asset_1}_{asset_2}_Correlation_63D"
        ].iloc[-1],

        "Latest_252D": rolling_correlations[
            f"{asset_1}_{asset_2}_Correlation_252D"
        ].iloc[-1]
    })

correlation_summary = pd.DataFrame(correlation_summary)

print("\n Cross-Asset Correlation Summary")

print(
    correlation_summary.to_string(
        index=False,
        float_format=lambda x: f"{x:.4f}"
    )
)

correlation_summary.to_csv(
    "data/processed/correlation_summary.csv",
    index=False
)

print("\n Correlation analysis saved successfully.")


# ==========================================
# 2C.3 - CORRELATION VISUALISATIONS
# ==========================================

figure_folder = Path("outputs/figures")

figure_folder.mkdir(
    parents=True,
    exist_ok=True
)

# Daily correlation heatmap
fig, ax = plt.subplots(figsize=(8, 6))

sns.heatmap(
    correlation_matrices["Daily"],
    annot=True,
    fmt=".2f",
    cmap="RdBu_r",
    center=0,
    vmin=-1,
    vmax=1,
    square=True,
    ax=ax
)

ax.set_title("Daily Cross-Asset Correlations: 2020–2025")

fig.tight_layout()

fig.savefig(
    figure_folder / "daily_correlation_heatmap.png",
    dpi=200
)

plt.close(fig)


# Rolling equity-bond correlation
fig, ax = plt.subplots(figsize=(12, 5))

ax.plot(
    rolling_correlations["Date"],
    rolling_correlations["SPY_TLT_Correlation_63D"],
    label="63-Day Correlation"
)

ax.plot(
    rolling_correlations["Date"],
    rolling_correlations["SPY_TLT_Correlation_252D"],
    label="252-Day Correlation"
)

ax.axhline(
    y=0,
    color="black",
    linestyle="--",
    alpha=0.5
)

ax.set_title("Rolling Equity-Bond Correlation")
ax.set_xlabel("Date")
ax.set_ylabel("Correlation")
ax.set_ylim(-1, 1)

ax.legend()
ax.grid(alpha=0.2)

fig.tight_layout()

fig.savefig(
    figure_folder / "rolling_equity_bond_correlation.png",
    dpi=200
)

plt.close(fig)

print("\n Correlation visualisations saved to:", figure_folder)
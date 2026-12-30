import pandas as pd
from pathlib import Path


# Load integrated dataset
processed_dir = Path("data/processed")

df = pd.read_csv(
    processed_dir / "market_regime_data.csv"
)

df["Date"] = pd.to_datetime(df["Date"])

df = df.sort_values("Date").reset_index(drop=True)


# Identify consecutive regime episodes
regime_labels = df["Previous_Day_Regime"].fillna(
    "Unavailable"
)

df["Episode_ID"] = (
    regime_labels.ne(regime_labels.shift(1))
    .cumsum()
)


# Select daily return columns
return_columns = [
    col for col in df.columns
    if col.endswith("_Daily_Return")
]


# Exclude observations without a classification
analysis_df = df[
    ~regime_labels.isin([
        "Unavailable",
        "Insufficient Data"
    ])
].copy()


# Calculate episode dates and duration
episode_summary = (
    analysis_df.groupby(
        ["Episode_ID", "Previous_Day_Regime"]
    )
    .agg(
        Start_Date=("Date", "min"),
        End_Date=("Date", "max"),
        Trading_Days=("Date", "count")
    )
    .reset_index()
)


# Calculate compounded asset returns
def calculate_compounded_return(returns):

    returns = returns.dropna()

    if returns.empty:
        return float("nan")

    return ((1 + returns / 100).prod() - 1) * 100


episode_returns = (
    analysis_df.groupby("Episode_ID")[return_columns]
    .agg(calculate_compounded_return)
    .reset_index()
)


# Combine episode information and returns
episode_results = pd.merge(
    episode_summary,
    episode_returns,
    on="Episode_ID",
    validate="one_to_one"
)

episode_results.columns = [
    col.replace("_Daily_Return", "_Episode_Return")
    for col in episode_results.columns
]


# Display results
print("\nRegime Episodes:")

print(
    episode_results.round(2).to_string(index=False)
)


# Save output
output_path = processed_dir / "regime_episode_returns.csv"

episode_results.to_csv(output_path, index=False)

print(f"\nEpisode analysis saved to: {output_path}")
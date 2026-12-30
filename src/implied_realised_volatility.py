from pathlib import Path

import numpy as np
import pandas as pd


# ============================================================
# 1. Configuration
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"

TRADING_DAYS = 252

VOLATILITY_WINDOW = 21


# ============================================================
# 2. Load financial and point-in-time data
# ============================================================

market = pd.read_csv(
    PROCESSED_DIR / "market_returns.csv",
    parse_dates=["Date"]
)

pit = pd.read_csv(
    PROCESSED_DIR / "point_in_time_data.csv",
    parse_dates=[
        "Date",
        "VIX_Observation_Date",
        "VIX_Release_Date"
    ]
)

market = market[
    ["Date", "SPY_Daily_Return"]
].sort_values("Date").reset_index(drop=True)

assert not market["Date"].duplicated().any()


# ============================================================
# 3. Recover original VIX observations
# ============================================================

vix_data = pit[
    [
        "Date",
        "VIX_Observation_Date",
        "VIX_Release_Date",
        "VIX_Initial_Value"
    ]
].copy()

vix_data["VIX_Initial_Value"] = pd.to_numeric(
    vix_data["VIX_Initial_Value"],
    errors="coerce"
)

vix_data = vix_data.dropna(
    subset=[
        "VIX_Observation_Date",
        "VIX_Initial_Value"
    ]
)

assert (
    vix_data["VIX_Observation_Date"]
    <= vix_data["Date"]
).all()

# Repeated forward-filled observations must contain
# consistent VIX values.

consistency = (
    vix_data.groupby(
        "VIX_Observation_Date"
    )["VIX_Initial_Value"]
    .nunique()
)

assert (
    consistency <= 1
).all(), "Inconsistent VIX observation values."

# Recover one row per original market observation date.

vix_history = (
    vix_data.groupby("VIX_Observation_Date")
    .agg(
        VIX_Close=("VIX_Initial_Value", "first"),
        VIX_Release_Date=("VIX_Release_Date", "min"),
        First_Visible_Trading_Date=("Date", "min")
    )
    .reset_index()
    .rename(columns={
        "VIX_Observation_Date": "Date"
    })
)

assert not vix_history["Date"].duplicated().any()

assert (vix_history["VIX_Close"] > 0).all()


# ============================================================
# 4. Merge original VIX observations with market returns
# ============================================================

df = market.merge(
    vix_history,
    on="Date",
    how="left",
    validate="one_to_one",
    indicator=True
)

merge_validation = df["_merge"].value_counts()

df = df.drop(columns="_merge")

# Do not forward-fill missing contemporaneous VIX quotes.


# ============================================================
# 5. Calculate historical and subsequent realised volatility
# ============================================================

df["SPY_Log_Return"] = np.log1p(
    df["SPY_Daily_Return"] / 100
)

df["Squared_Log_Return"] = (
    df["SPY_Log_Return"] ** 2
)

rolling_variance = (
    df["Squared_Log_Return"]
    .rolling(
        VOLATILITY_WINDOW,
        min_periods=VOLATILITY_WINDOW
    )
    .sum()
)

# Trailing volatility includes the current trading day's
# realised return.

df["Trailing_Realised_Vol_21D"] = (
    np.sqrt(
        rolling_variance
        * TRADING_DAYS
        / VOLATILITY_WINDOW
    ) * 100
)

# Future volatility includes trading days T+1 to T+21.
# It must be treated as an outcome, never as a predictor.

df["Forward_Realised_Vol_21D"] = (
    np.sqrt(
        rolling_variance.shift(-VOLATILITY_WINDOW)
        * TRADING_DAYS
        / VOLATILITY_WINDOW
    ) * 100
)

df["Forward_End_Date"] = (
    df["Date"].shift(-VOLATILITY_WINDOW)
)

df["Forward_Horizon_Calendar_Days"] = (
    df["Forward_End_Date"] - df["Date"]
).dt.days


# ============================================================
# 6. Calculate market-implied movements
# ============================================================

df["Implied_30D_Move_Pct"] = (
    df["VIX_Close"] * np.sqrt(30 / 365)
)

df["Implied_Daily_Vol_Approx_Pct"] = (
    df["VIX_Close"] / np.sqrt(TRADING_DAYS)
)

forward_log_return = (
    df["SPY_Log_Return"]
    .rolling(VOLATILITY_WINDOW)
    .sum()
    .shift(-VOLATILITY_WINDOW)
)

df["Forward_Return_21D_Pct"] = (
    np.expm1(forward_log_return) * 100
)

df["Absolute_Forward_Return_21D_Pct"] = (
    df["Forward_Return_21D_Pct"].abs()
)


# ============================================================
# 7. Implied and realised variance
# ============================================================

df["Implied_Variance"] = (
    df["VIX_Close"] ** 2
)

df["Forward_Realised_Variance"] = (
    df["Forward_Realised_Vol_21D"] ** 2
)

df["Ex_Post_Variance_Spread"] = (
    df["Implied_Variance"]
    - df["Forward_Realised_Variance"]
)

df["Ex_Post_Volatility_Spread_PP"] = (
    df["VIX_Close"]
    - df["Forward_Realised_Vol_21D"]
)

# This spread uses exclusively historical information.

df["Implied_Trailing_Spread_PP"] = (
    df["VIX_Close"]
    - df["Trailing_Realised_Vol_21D"]
)


# ============================================================
# 8. Define volatility environments
# ============================================================

df["Volatility_Environment"] = pd.cut(
    df["VIX_Close"],
    bins=[
        0,
        15,
        20,
        30,
        np.inf
    ],
    labels=[
        "Low",
        "Normal",
        "Elevated",
        "High"
    ],
    right=False
)

df["Year"] = df["Date"].dt.year


# ============================================================
# 9. Construct common forecast evaluation sample
# ============================================================

required_features = [
    "VIX_Close",
    "Trailing_Realised_Vol_21D",
    "Forward_Realised_Vol_21D"
]

df["Evaluation_Eligible"] = (
    df[required_features]
    .notna()
    .all(axis=1)
)

eligible = df.loc[
    df["Evaluation_Eligible"]
].copy()

assert (
    eligible["Forward_End_Date"]
    > eligible["Date"]
).all()

eligible["Within_Implied_Move"] = (
    eligible["Absolute_Forward_Return_21D_Pct"]
    <= eligible["Implied_30D_Move_Pct"]
)

# Adjacent 21-day forward windows overlap substantially.
# Create an additional non-overlapping sensitivity sample.

selected_indices = []

previous_end = None

for index, row in eligible.iterrows():

    if (
        previous_end is None
        or row["Date"] >= previous_end
    ):

        selected_indices.append(index)

        previous_end = row["Forward_End_Date"]

df["Non_Overlapping_Window"] = False

df.loc[
    selected_indices,
    "Non_Overlapping_Window"
] = True

non_overlapping = eligible.loc[
    selected_indices
].copy()


# ============================================================
# 10. Evaluate volatility forecasts
# ============================================================

def evaluate_volatility_forecasts(data, sample_name):

    records = []

    actual = data[
        "Forward_Realised_Vol_21D"
    ].to_numpy()

    models = {
        "VIX": "VIX_Close",
        "Trailing_Realised_Volatility": (
            "Trailing_Realised_Vol_21D"
        )
    }

    for model, column in models.items():

        predicted = data[column].to_numpy()

        errors = predicted - actual

        correlation = (
            pd.Series(predicted)
            .corr(pd.Series(actual))
        )

        records.append({
            "Sample": sample_name,
            "Model": model,
            "Observations": len(data),
            "Mean_Forecast_Volatility": (
                np.mean(predicted)
            ),
            "Mean_Realised_Volatility": (
                np.mean(actual)
            ),
            "Mean_Forecast_Error_PP": (
                np.mean(errors)
            ),
            "MAE": np.mean(np.abs(errors)),
            "RMSE": np.sqrt(np.mean(errors ** 2)),
            "Forecast_Realised_Correlation": (
                correlation
            ),
            "Forecast_Above_Realised_Pct": (
                np.mean(predicted > actual) * 100
            )
        })

    return pd.DataFrame(records)


full_metrics = evaluate_volatility_forecasts(
    eligible,
    "Full Sample"
)

non_overlapping_metrics = (
    evaluate_volatility_forecasts(
        non_overlapping,
        "Non-Overlapping Windows"
    )
)

evaluation_metrics = pd.concat(
    [
        full_metrics,
        non_overlapping_metrics
    ],
    ignore_index=True
)


# ============================================================
# 11. Annual volatility analysis
# ============================================================

annual_summary = (
    eligible.groupby("Year")
    .agg(
        Observations=("Date", "size"),
        Mean_VIX=("VIX_Close", "mean"),
        Mean_Trailing_Volatility=(
            "Trailing_Realised_Vol_21D",
            "mean"
        ),
        Mean_Forward_Volatility=(
            "Forward_Realised_Vol_21D",
            "mean"
        ),
        Mean_Volatility_Spread_PP=(
            "Ex_Post_Volatility_Spread_PP",
            "mean"
        ),
        Mean_Variance_Spread=(
            "Ex_Post_Variance_Spread",
            "mean"
        ),
        Mean_Implied_Move=(
            "Implied_30D_Move_Pct",
            "mean"
        ),
        Within_Implied_Move_Pct=(
            "Within_Implied_Move",
            lambda x: x.mean() * 100
        )
    )
    .reset_index()
)


# ============================================================
# 12. Volatility environment analysis
# ============================================================

regime_summary = (
    eligible.groupby(
        "Volatility_Environment",
        observed=True
    )
    .agg(
        Observations=("Date", "size"),
        Mean_VIX=("VIX_Close", "mean"),
        Mean_Forward_Realised_Vol=(
            "Forward_Realised_Vol_21D",
            "mean"
        ),
        Mean_Volatility_Spread_PP=(
            "Ex_Post_Volatility_Spread_PP",
            "mean"
        ),
        Mean_Variance_Spread=(
            "Ex_Post_Variance_Spread",
            "mean"
        ),
        Implied_Above_Realised_Pct=(
            "Ex_Post_Volatility_Spread_PP",
            lambda x: (x > 0).mean() * 100
        )
    )
    .reset_index()
)


# ============================================================
# 13. Save datasets
# ============================================================

vix_history.to_csv(
    PROCESSED_DIR / "vix_observation_history.csv",
    index=False
)

df.to_csv(
    PROCESSED_DIR / "implied_realised_volatility.csv",
    index=False
)

evaluation_metrics.to_csv(
    PROCESSED_DIR / "volatility_forecast_metrics.csv",
    index=False
)

annual_summary.to_csv(
    PROCESSED_DIR / "annual_volatility_summary.csv",
    index=False
)

regime_summary.to_csv(
    PROCESSED_DIR / "volatility_environment_summary.csv",
    index=False
)


# ============================================================
# 14. Diagnostics
# ============================================================

print("\nRecovered Original VIX Observations:")
print(len(vix_history))

print("\nMarket and VIX Merge Validation:")
print(merge_validation)

print("\nImplied and Realised Volatility Dataset Shape:")
print(df.shape)

print("\nMissing Contemporaneous VIX Observations:")
print(df["VIX_Close"].isna().sum())

print("\nDates Without Contemporaneous VIX:")
print(
    df.loc[
        df["VIX_Close"].isna(),
        "Date"
    ].to_string(index=False)
)

print("\nCommon Evaluation Sample:")
print(len(eligible))

print("\nNon-Overlapping Evaluation Windows:")
print(len(non_overlapping))

print("\nForward Horizon Calendar Days:")
print(
    eligible[
        "Forward_Horizon_Calendar_Days"
    ].describe().round(2)
)

print("\nVolatility Forecast Evaluation:")
print(
    evaluation_metrics.round(4)
    .to_string(index=False)
)

print("\nAnnual Implied and Realised Volatility:")
print(
    annual_summary.round(4)
    .to_string(index=False)
)

print("\nVolatility Environment Summary:")
print(
    regime_summary.round(4)
    .to_string(index=False)
)

print("\nLargest VIX Observations:")
print(
    eligible.nlargest(5, "VIX_Close")[
        [
            "Date",
            "VIX_Close",
            "Forward_Realised_Vol_21D",
            "Ex_Post_Volatility_Spread_PP",
            "Ex_Post_Variance_Spread"
        ]
    ].round(4).to_string(index=False)
)

print("\nImplied and realised volatility analysis completed.")


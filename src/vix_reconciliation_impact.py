
from pathlib import Path

import numpy as np
import pandas as pd


# ============================================================
# 1. Configuration and source datasets
# ============================================================

ROOT = Path(__file__).resolve().parents[1]
PROCESSED = ROOT / "data" / "processed"

WINDOW = 21
EVENT_WINDOW = 3

returns = pd.read_csv(
    PROCESSED / "market_returns.csv",
    parse_dates=["Date"],
)

reconciliation = pd.read_csv(
    PROCESSED / "vix_source_reconciliation.csv",
    parse_dates=["Date"],
)

events = pd.read_csv(
    PROCESSED / "announcement_volatility_events.csv",
    parse_dates=[
        "Release_Date",
        "Event_Trading_Date",
    ],
)

old_event_summary = pd.read_csv(
    PROCESSED / "announcement_volatility_summary.csv"
)

market = returns[
    ["Date", "SPY_Daily_Return"]
].merge(
    reconciliation[
        [
            "Date",
            "Original_VIX_Close",
            "Reconciled_VIX_Close",
        ]
    ],
    on="Date",
    how="left",
    validate="one_to_one",
)

market = market.sort_values(
    "Date"
).reset_index(drop=True)

market["Trading_Index"] = np.arange(
    len(market)
)

assert len(market) == 1508

assert market[
    "Reconciled_VIX_Close"
].notna().all()

original_available = market[
    "Original_VIX_Close"
].notna()

assert np.allclose(
    market.loc[
        original_available,
        "Original_VIX_Close",
    ],
    market.loc[
        original_available,
        "Reconciled_VIX_Close",
    ],
    atol=1e-6,
    rtol=0,
)


# ============================================================
# 2. Reconstruct implied and realised volatility features
# ============================================================

market["Trailing_Realised_Vol_21D"] = (
    market["SPY_Daily_Return"]
    .rolling(WINDOW, min_periods=WINDOW)
    .std()
    * np.sqrt(252)
)

market["Forward_Realised_Vol_21D"] = (
    market["Trailing_Realised_Vol_21D"]
    .shift(-WINDOW)
)

market["Prior_Forward_Realised_Vol_21D"] = (
    market["Trailing_Realised_Vol_21D"]
    .shift(-(WINDOW - 1))
)

market["Year"] = market["Date"].dt.year

market["Weekday"] = (
    market["Date"].dt.day_of_week
)


# ============================================================
# 3. Volatility forecast evaluation
# ============================================================

def forecast_metrics(predicted, realised):

    error = predicted - realised

    return {
        "Observations": len(error),

        "Mean_Forecast_Volatility": (
            predicted.mean()
        ),

        "Mean_Realised_Volatility": (
            realised.mean()
        ),

        "Mean_Forecast_Error_PP": (
            error.mean()
        ),

        "MAE": error.abs().mean(),

        "RMSE": np.sqrt(
            (error**2).mean()
        ),

        " Forecast_Realised_Correlation".strip(): (
            predicted.corr(realised)
        ),

        "Forecast_Above_Realised_Pct": (
            (predicted > realised).mean() * 100
        ),
    }


def nonoverlapping_sample(df):

    selected = []

    last_position = -WINDOW

    for index, row in df.iterrows():

        position = row["Trading_Index"]

        if position - last_position >= WINDOW:

            selected.append(index)

            last_position = position

    return df.loc[selected]


forecast_records = []

for version, vix_column in [
    ("Original", "Original_VIX_Close"),
    ("Reconciled", "Reconciled_VIX_Close"),
]:

    common = market.dropna(
        subset=[
            vix_column,
            "Trailing_Realised_Vol_21D",
            "Forward_Realised_Vol_21D",
        ]
    )

    forecast_samples = {
        "Full Sample": common,

        "Non-Overlapping Windows": (
            nonoverlapping_sample(common)
        ),
    }

    for sample_name, sample in forecast_samples.items():

        for model, column in [
            ("VIX", vix_column),

            (
                "Trailing Realised Volatility",
                "Trailing_Realised_Vol_21D",
            ),
        ]:

            metrics = forecast_metrics(
                sample[column],
                sample["Forward_Realised_Vol_21D"],
            )

            forecast_records.append({
                "Version": version,
                "Sample": sample_name,
                "Model": model,
                **metrics,
            })


forecasts = pd.DataFrame(forecast_records)

print("Volatility Forecast Reconciliation:")

print(
    forecasts.round(4).to_string(index=False)
)


# ============================================================
# 4. Validate reproduction of Milestone 6A
# ============================================================

original_baseline = forecasts.loc[
    (forecasts["Version"] == "Original")
    & (forecasts["Sample"] == "Full Sample")
    & (forecasts["Model"] == "VIX")
].iloc[0]

baseline_6a_reproduced = (
    original_baseline["Observations"] == 1432

    and np.isclose(
        original_baseline["MAE"],
        7.1428,
        atol=0.0001,
    )

    and np.isclose(
        original_baseline["RMSE"],
        10.6179,
        atol=0.0001,
    )
)

print("\nOriginal 6A Baseline Reproduced:")
print(baseline_6a_reproduced)

if not baseline_6a_reproduced:

    print(
        "WARNING: Original 6A results differ. "
        "Inspect the realised-volatility conventions "
        "before replacing previous findings."
    )


# ============================================================
# 5. Establish identical announcement samples
# ============================================================

metadata_columns = [
    "Event_ID",
    "Report",
    "Release_Date",
    "Event_Trading_Date",
    "Trading_Index",
    "Trading_Day_Release",
    "No_Same_Day_Overlap",
    "Reduced_Overlap",
]

event_metadata = events[
    metadata_columns
].copy()

for column in [
    "Trading_Day_Release",
    "No_Same_Day_Overlap",
    "Reduced_Overlap",
]:

    event_metadata[column] = (
        event_metadata[column]
        .astype(str)
        .str.lower()
        .eq("true")
    )

mapped_dates = market.iloc[
    event_metadata["Trading_Index"].to_numpy()
]["Date"].to_numpy()

assert np.array_equal(
    mapped_dates,
    event_metadata[
        "Event_Trading_Date"
    ].to_numpy(),
)

excluded = np.zeros(
    len(market),
    dtype=bool,
)

for position in event_metadata["Trading_Index"]:

    start = max(
        0,
        position - EVENT_WINDOW,
    )

    end = min(
        len(market),
        position + EVENT_WINDOW + 1,
    )

    excluded[start:end] = True


# ============================================================
# 6. Recompute announcement volatility statistics
# ============================================================

event_records = []
path_records = []

reconciled_events = None

for version, vix_column in [
    ("Original", "Original_VIX_Close"),
    ("Reconciled", "Reconciled_VIX_Close"),
]:

    daily = market.copy()

    daily["VIX_Close"] = daily[vix_column]

    daily["Prior_VIX"] = (
        daily["VIX_Close"].shift(1)
    )

    daily["VIX_Event_Change_PP"] = (
        daily["VIX_Close"].diff()
    )

    daily["Absolute_VIX_Change_PP"] = (
        daily["VIX_Event_Change_PP"].abs()
    )

    daily["Pre_Event_VIX_Change_PP"] = (
        daily["VIX_Close"].shift(1)
        - daily["VIX_Close"].shift(3)
    )

    daily["Post_Event_1D_VIX_Change_PP"] = (
        daily["VIX_Close"].shift(-1)
        - daily["VIX_Close"]
    )

    daily["Post_Event_3D_VIX_Change_PP"] = (
        daily["VIX_Close"].shift(-3)
        - daily["VIX_Close"]
    )

    daily["Prior_Volatility_Spread_PP"] = (
        daily["Prior_VIX"]
        - daily["Prior_Forward_Realised_Vol_21D"]
    )

    daily["Event_Volatility_Spread_PP"] = (
        daily["VIX_Close"]
        - daily["Forward_Realised_Vol_21D"]
    )

    # Recompute the same year-and-weekday benchmark.

    benchmark = daily.loc[
        ~excluded
        & daily["VIX_Event_Change_PP"].notna()
    ]

    benchmark_means = (
        benchmark
        .groupby(
            ["Year", "Weekday"],
            as_index=False,
        )
        .agg(
            Benchmark_Mean_Absolute_VIX_Change_PP=(
                "Absolute_VIX_Change_PP",
                "mean",
            )
        )
    )

    merged = event_metadata.merge(
        daily.drop(columns="Date"),
        on="Trading_Index",
        how="left",
        validate="many_to_one",
    )

    merged = merged.merge(
        benchmark_means,
        on=["Year", "Weekday"],
        how="left",
        validate="many_to_one",
    )

    samples = {
        "All Trading-Day Releases": (
            merged["Trading_Day_Release"]
        ),

        "Primary - No Same-Day Overlap": (
            merged["Trading_Day_Release"]
            & merged["No_Same_Day_Overlap"]
        ),

        "Reduced Overlap": (
            merged["Trading_Day_Release"]
            & merged["Reduced_Overlap"]
        ),
    }

    for sample_name, mask in samples.items():

        for report, group in merged.loc[
            mask
        ].groupby("Report"):

            valid = group.dropna(
                subset=["VIX_Event_Change_PP"]
            )

            matched = valid.dropna(
                subset=[
                    "Benchmark_Mean_Absolute_VIX_Change_PP"
                ]
            )

            benchmark_mean = matched[
                "Benchmark_Mean_Absolute_VIX_Change_PP"
            ].mean()

            movement_ratio = (
                matched[
                    "Absolute_VIX_Change_PP"
                ].mean() / benchmark_mean

                if pd.notna(benchmark_mean)
                and benchmark_mean > 0

                else np.nan
            )

            event_records.append({
                "Version": version,
                "Sample": sample_name,
                "Report": report,
                "Events": len(group),

                "Valid_VIX_Event_Changes": len(valid),

                "Matched_Benchmark_Events": len(matched),

                "Mean_Event_VIX_Change_PP": (
                    valid["VIX_Event_Change_PP"].mean()
                ),

                "VIX_Movement_Ratio": movement_ratio,

                "Probability_VIX_Rises_Pct": (
                    (
                        valid["VIX_Event_Change_PP"] > 0
                    ).mean() * 100
                ),

                "Mean_Pre_Event_VIX_Change_PP": (
                    group[
                        "Pre_Event_VIX_Change_PP"
                    ].mean()
                ),

                "Mean_Post_Event_1D_VIX_Change_PP": (
                    group[
                        "Post_Event_1D_VIX_Change_PP"
                    ].mean()
                ),

                "Mean_Post_Event_3D_VIX_Change_PP": (
                    group[
                        "Post_Event_3D_VIX_Change_PP"
                    ].mean()
                ),

                "Mean_Prior_Volatility_Spread_PP": (
                    group[
                        "Prior_Volatility_Spread_PP"
                    ].mean()
                ),

                "Mean_Event_Volatility_Spread_PP": (
                    group[
                        "Event_Volatility_Spread_PP"
                    ].mean()
                ),
            })

    # Recreate event paths using complete and original data.

    for event in merged.itertuples(index=False):

        if event.Trading_Index == 0:

            prior_vix = np.nan

        else:

            prior_vix = daily.iloc[
                event.Trading_Index - 1
            ]["VIX_Close"]

        for event_day in range(-3, 4):

            position = event.Trading_Index + event_day

            if not 0 <= position < len(daily):

                continue

            current = daily.iloc[position]

            path_records.append({
                "Version": version,
                "Event_ID": event.Event_ID,
                "Report": event.Report,
                "Event_Day": event_day,
                "Date": current["Date"],
                "Trading_Day_Release": (
                    event.Trading_Day_Release
                ),
                "No_Same_Day_Overlap": (
                    event.No_Same_Day_Overlap
                ),
                "Reduced_Overlap": event.Reduced_Overlap,
                "VIX_Close": current["VIX_Close"],
                "VIX_Change_From_Prior_Close_PP": (
                    current["VIX_Close"] - prior_vix
                ),
            })

    if version == "Reconciled":

        reconciled_events = merged.copy()


event_summary = pd.DataFrame(event_records)

event_paths = pd.DataFrame(path_records)


# ============================================================
# 7. Verify reproduction of Milestone 6D
# ============================================================

reproduced = event_summary.loc[
    event_summary["Version"] == "Original"
].merge(
    old_event_summary[
        [
            "Sample",
            "Report",
            "Valid_VIX_Event_Changes",
            "Mean_Event_VIX_Change_PP",
            "VIX_Movement_Ratio",
        ]
    ],
    on=["Sample", "Report"],
    suffixes=("_Reproduced", "_Previous"),
    validate="one_to_one",
)

baseline_6d_reproduced = (
    len(reproduced) == len(old_event_summary)

    and all(
        np.allclose(
            reproduced[f"{column}_Reproduced"],
            reproduced[f"{column}_Previous"],
            atol=1e-7,
            rtol=0,
            equal_nan=True,
        )

        for column in [
            "Valid_VIX_Event_Changes",
            "Mean_Event_VIX_Change_PP",
            "VIX_Movement_Ratio",
        ]
    )
)

print("\nOriginal 6D Baseline Reproduced:")
print(baseline_6d_reproduced)


# ============================================================
# 8. Compare original and reconciled findings
# ============================================================

primary = event_summary.loc[
    event_summary["Sample"]
    == "Primary - No Same-Day Overlap"
]

comparison_columns = [
    "Valid_VIX_Event_Changes",
    "Mean_Event_VIX_Change_PP",
    "VIX_Movement_Ratio",
    "Probability_VIX_Rises_Pct",
]

print("\nOriginal vs Reconciled Announcement Findings:")

for column in comparison_columns:

    comparison = primary.pivot(
        index="Report",
        columns="Version",
        values=column,
    )

    comparison["Difference"] = (
        comparison["Reconciled"]
        - comparison["Original"]
    )

    print(f"\n{column}:")

    print(
        comparison.round(4).to_string()
    )


# ============================================================
# 9. Check Monte Carlo calibration dates
# ============================================================

calibration = pd.read_csv(
    PROCESSED / "macro_scenario_residuals.csv",
    parse_dates=["Release_Date"],
)

calibration = calibration[
    ["Report", "Release_Date"]
].drop_duplicates()

calibration["Original_VIX_Change_PP"] = (
    calibration["Release_Date"].map(
        market.assign(
            VIX_Change=market[
                "Original_VIX_Close"
            ].diff()
        ).set_index("Date")["VIX_Change"]
    )
)

calibration["Reconciled_VIX_Change_PP"] = (
    calibration["Release_Date"].map(
        market.assign(
            VIX_Change=market[
                "Reconciled_VIX_Close"
            ].diff()
        ).set_index("Date")["VIX_Change"]
    )
)

calibration["Difference"] = (
    calibration["Reconciled_VIX_Change_PP"]
    - calibration["Original_VIX_Change_PP"]
)

calibration["VIX_Input_Unchanged"] = np.isclose(
    calibration["Original_VIX_Change_PP"],
    calibration["Reconciled_VIX_Change_PP"],
    atol=1e-6,
    rtol=0,
)

print("\nMonte Carlo Calibration Input Audit:")

print(
    calibration
    .groupby("Report")["VIX_Input_Unchanged"]
    .agg(["count", "sum"])
    .to_string()
)


# ============================================================
# 10. Final validation
# ============================================================

validation = {
    "Research_Trading_Days": len(market),

    "Remaining_Missing_Reconciled_VIX": int(
        market[
            "Reconciled_VIX_Close"
        ].isna().sum()
    ),

    "Original_6A_Baseline_Reproduced": bool(
        baseline_6a_reproduced
    ),

    "Original_6D_Baseline_Reproduced": bool(
        baseline_6d_reproduced
    ),

    "Volatility_Forecast_Comparisons": len(forecasts),

    "Announcement_Summary_Observations": len(
        event_summary
    ),

    "Announcement_Path_Observations": len(
        event_paths
    ),

    "Calibration_Events_Checked": len(calibration),

    "Calibration_Inputs_Changed_Or_Unverified": int(
        (~calibration["VIX_Input_Unchanged"]).sum()
    ),

    "Original_Data_Overwritten": False,
}

print("\nFinal VIX Impact Audit:")

for key, value in validation.items():

    print(f"{key}: {value}")


# ============================================================
# 11. Save audit outputs
# ============================================================

outputs = {
    "vix_refresh_daily.csv": market,

    "vix_forecast_refresh_comparison.csv": forecasts,

    "announcement_volatility_refresh_comparison.csv": (
        event_summary
    ),

    "announcement_volatility_reconciled_events.csv": (
        reconciled_events
    ),

    "announcement_volatility_refresh_paths.csv": (
        event_paths
    ),

    "macro_vix_calibration_refresh_audit.csv": (
        calibration
    ),

    "vix_refresh_validation.csv": (
        pd.DataFrame([validation])
    ),
}

for filename, dataset in outputs.items():

    dataset.to_csv(
        PROCESSED / filename,
        index=False,
    )

print(f"\nDatasets Saved: {len(outputs)}")

if not (
    baseline_6a_reproduced
    and baseline_6d_reproduced
    and calibration["VIX_Input_Unchanged"].all()
):

    print(
        "\nWARNING: Review outstanding validation checks."
    )

else:

    print(
        "\nVIX reconciliation impact audit "
        "successfully completed."
    )



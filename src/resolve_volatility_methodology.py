
from pathlib import Path

import numpy as np
import pandas as pd


# ============================================================
# 1. Configuration
# ============================================================

ROOT = Path(__file__).resolve().parents[1]
PROCESSED = ROOT / "data" / "processed"

WINDOW = 21

returns = pd.read_csv(
    PROCESSED / "market_returns.csv",
    parse_dates=["Date"],
)

reconciliation = pd.read_csv(
    PROCESSED / "vix_source_reconciliation.csv",
    parse_dates=["Date"],
)

reference = returns[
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

reference = reference.sort_values(
    "Date"
).reset_index(drop=True)


# ============================================================
# 2. Identify original 6A daily dataset
# ============================================================

candidates = []

for file in sorted(PROCESSED.glob("*.csv")):

    try:

        columns = pd.read_csv(
            file,
            nrows=0,
        ).columns.tolist()

    except Exception:

        continue

    required = [
        "Date",
        "VIX_Close",
        "Forward_Realised_Vol_21D",
    ]

    if not all(
        column in columns
        for column in required
    ):

        continue

    trailing_candidates = [
        column
        for column in columns
        if "trailing" in column.lower()
        and "vol" in column.lower()
        and "21" in column.lower()
    ]

    if len(trailing_candidates) != 1:

        continue

    trailing_column = trailing_candidates[0]

    source = pd.read_csv(
        file,
        parse_dates=["Date"],
    )

    if source.shape != (1508, 24):

        continue

    if source["Date"].duplicated().any():

        continue

    source = source.sort_values(
        "Date"
    ).reset_index(drop=True)

    if not np.array_equal(
        source["Date"].to_numpy(),
        reference["Date"].to_numpy(),
    ):

        continue

    if not np.allclose(
        source["VIX_Close"],
        reference["Original_VIX_Close"],
        atol=1e-6,
        rtol=0,
        equal_nan=True,
    ):

        continue

    candidates.append({
        "Filename": file.name,
        "Trailing_Column": trailing_column,
        "Data": source,
    })


print("Original 6A Dataset Candidates:")

for candidate in candidates:

    print(
        candidate["Filename"],
        candidate["Trailing_Column"],
    )

if not candidates:

    raise ValueError(
        "Original 6A daily dataset could not be identified. "
        "Check the outputs saved by "
        "implied_realised_volatility.py."
    )

selected = candidates[0]

source = selected["Data"]

trailing_column = selected["Trailing_Column"]

# Do not silently select between conflicting candidates.

for candidate in candidates[1:]:

    other = candidate["Data"]

    for left, right in [
        (
            source[trailing_column],
            other[candidate["Trailing_Column"]],
        ),
        (
            source["Forward_Realised_Vol_21D"],
            other["Forward_Realised_Vol_21D"],
        ),
    ]:

        if not np.allclose(
            left,
            right,
            atol=1e-6,
            rtol=0,
            equal_nan=True,
        ):

            raise ValueError(
                "Multiple conflicting original 6A "
                "datasets detected."
            )

print("\nSelected Original Dataset:")
print(selected["Filename"])

print("\nOriginal Trailing Volatility Column:")
print(trailing_column)

reference["Stored_Trailing_Vol"] = pd.to_numeric(
    source[trailing_column],
    errors="coerce",
)

reference["Stored_Forward_Vol"] = pd.to_numeric(
    source["Forward_Realised_Vol_21D"],
    errors="coerce",
)


# ============================================================
# 3. Test realised-volatility calculation conventions
# ============================================================

simple_returns = pd.to_numeric(
    reference["SPY_Daily_Return"],
    errors="coerce",
)

log_returns = (
    np.log1p(simple_returns / 100) * 100
)

convention_records = []

for return_type, daily_returns in [
    ("Simple Returns", simple_returns),
    ("Log Returns", log_returns),
]:

    rolling = daily_returns.rolling(
        WINDOW,
        min_periods=WINDOW,
    )

    candidates = {
        "Sample Standard Deviation": (
            rolling.std(ddof=1)
            * np.sqrt(252)
        ),

        "Population Standard Deviation": (
            rolling.std(ddof=0)
            * np.sqrt(252)
        ),

        "Root Mean Square": (
            np.sqrt(
                (daily_returns**2)
                .rolling(WINDOW)
                .mean()
                * 252
            )
        ),
    }

    for convention, trailing in candidates.items():

        for forward_shift in [20, 21]:

            forward = trailing.shift(
                -forward_shift
            )

            for horizon, calculated, stored in [
                (
                    "Trailing",
                    trailing,
                    reference["Stored_Trailing_Vol"],
                ),
                (
                    "Forward",
                    forward,
                    reference["Stored_Forward_Vol"],
                ),
            ]:

                valid = (
                    calculated.notna()
                    & stored.notna()
                )

                difference = (
                    calculated[valid]
                    - stored[valid]
                ).abs()

                missing_mismatch = (
                    calculated.isna()
                    != stored.isna()
                ).sum()

                convention_records.append({
                    "Return_Type": return_type,
                    "Volatility_Convention": convention,
                    "Forward_Shift": forward_shift,
                    "Horizon": horizon,
                    "Common_Observations": int(valid.sum()),
                    "Mean_Absolute_Difference": (
                        difference.mean()
                    ),
                    "Maximum_Absolute_Difference": (
                        difference.max()
                    ),
                    "Missing_Pattern_Mismatches": int(
                        missing_mismatch
                    ),
                    "Daily_Values_Matched": (
                        len(difference) > 0
                        and difference.max() <= 1e-6
                        and missing_mismatch == 0
                    ),
                })


conventions = pd.DataFrame(
    convention_records
)

conventions = conventions.sort_values([
    "Horizon",
    "Mean_Absolute_Difference",
])

print("\nBest Realised Volatility Conventions:")

print(
    conventions
    .groupby("Horizon")
    .head(3)
    .round(10)
    .to_string(index=False)
)

print("\nExact Daily Methodology Matches:")

print(
    conventions.loc[
        conventions["Daily_Values_Matched"]
    ].round(10).to_string(index=False)
)


# ============================================================
# 4. Evaluate original and reconciled VIX
# ============================================================

records = []

reference["Trading_Index"] = np.arange(
    len(reference)
)

for version, vix_column in [
    ("Original", "Original_VIX_Close"),
    ("Reconciled", "Reconciled_VIX_Close"),
]:

    common = reference.dropna(
        subset=[
            vix_column,
            "Stored_Trailing_Vol",
            "Stored_Forward_Vol",
        ]
    )

    selected_indices = []

    previous_position = -WINDOW

    for index, row in common.iterrows():

        position = row["Trading_Index"]

        if position - previous_position >= WINDOW:

            selected_indices.append(index)

            previous_position = position

    samples = {
        "Full Sample": common,

        "Non-Overlapping Windows": (
            common.loc[selected_indices]
        ),
    }

    for sample_name, sample in samples.items():

        for model, column in [
            ("VIX", vix_column),

            (
                "Trailing Realised Volatility",
                "Stored_Trailing_Vol",
            ),
        ]:

            predicted = sample[column]

            realised = sample["Stored_Forward_Vol"]

            error = predicted - realised

            records.append({
                "Version": version,
                "Sample": sample_name,
                "Model": model,
                "Observations": len(sample),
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
                "Forecast_Realised_Correlation": (
                    predicted.corr(realised)
                ),
                "Forecast_Above_Realised_Pct": (
                    (predicted > realised).mean()
                    * 100
                ),
            })


results = pd.DataFrame(records)

print("\nFinal Volatility Forecast Reconciliation:")

print(
    results.round(4).to_string(index=False)
)


# ============================================================
# 5. Reproduce previously reported 6A benchmarks
# ============================================================

expected = [
    (
        "Full Sample",
        "VIX",
        1432,
        7.1428,
        10.6179,
    ),
    (
        "Full Sample",
        "Trailing Realised Volatility",
        1432,
        6.5841,
        12.1325,
    ),
    (
        "Non-Overlapping Windows",
        "VIX",
        70,
        7.0819,
        10.2932,
    ),
    (
        "Non-Overlapping Windows",
        "Trailing Realised Volatility",
        70,
        6.2969,
        11.5784,
    ),
]

validation_records = []

for sample, model, count, mae, rmse in expected:

    actual = results.loc[
        (results["Version"] == "Original")
        & (results["Sample"] == sample)
        & (results["Model"] == model)
    ].iloc[0]

    passed = (
        actual["Observations"] == count

        and np.isclose(
            actual["MAE"],
            mae,
            atol=0.0001,
            rtol=0,
        )

        and np.isclose(
            actual["RMSE"],
            rmse,
            atol=0.0001,
            rtol=0,
        )
    )

    validation_records.append({
        "Sample": sample,
        "Model": model,
        "Expected_Observations": count,
        "Actual_Observations": actual["Observations"],
        "Expected_MAE": mae,
        "Actual_MAE": actual["MAE"],
        "Expected_RMSE": rmse,
        "Actual_RMSE": actual["RMSE"],
        "Passed": passed,
    })


validation = pd.DataFrame(
    validation_records
)

print("\nOriginal 6A Benchmark Reproduction:")

print(
    validation.round(6).to_string(index=False)
)


# ============================================================
# 6. Updated volatility and variance spreads
# ============================================================

reference["Reconciled_Volatility_Spread_PP"] = (
    reference["Reconciled_VIX_Close"]
    - reference["Stored_Forward_Vol"]
)

reference["Reconciled_Variance_Spread"] = (
    reference["Reconciled_VIX_Close"]**2
    - reference["Stored_Forward_Vol"]**2
)


# ============================================================
# 7. Save final audit datasets
# ============================================================

outputs = {
    "vix_6a_convention_audit.csv": conventions,

    "vix_6a_final_daily_reconciliation.csv": reference,

    "vix_6a_final_forecast_comparison.csv": results,

    "vix_6a_baseline_validation.csv": validation,
}

for filename, dataset in outputs.items():

    dataset.to_csv(
        PROCESSED / filename,
        index=False,
    )

print("\nAll Original 6A Benchmarks Reproduced:")
print(validation["Passed"].all())

print("\nRemaining Missing Reconciled VIX Observations:")
print(reference["Reconciled_VIX_Close"].isna().sum())

print(f"\nDatasets Saved: {len(outputs)}")

if validation["Passed"].all():

    print(
        "\nOriginal 6A baseline successfully reproduced."
    )

else:

    print(
        "\nWARNING: Further methodology review required."
    )



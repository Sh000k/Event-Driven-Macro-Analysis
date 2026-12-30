from pathlib import Path

import numpy as np
import pandas as pd


# ============================================================
# 1. File paths
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"

INPUT_FILE = PROCESSED_DIR / "daily_econometric_panel.csv"


# ============================================================
# 2. Model configuration
# ============================================================

ASSETS = ["SPY", "QQQ", "TLT", "GLD", "USO", "UUP"]

FINANCIAL_FEATURES = [
    "Prior_Return_1D",
    "Prior_Volatility_21D",
    "Prior_Treasury_Change_5D",
    "Prior_VIX_Change_5D"
]

MACRO_FEATURES = [
    "Prior_Inflation_Momentum_63D",
    "Prior_GDP_Momentum_63D",
    "Prior_FedFunds_Change_63D",
    "Prior_Unemployment_Change_63D"
]

FEATURES = FINANCIAL_FEATURES + MACRO_FEATURES

TARGET = "Return_Pct"


# ============================================================
# 3. Load econometric dataset
# ============================================================

df = pd.read_csv(
    INPUT_FILE,
    parse_dates=["Date", "Feature_As_Of_Date"]
)

df = df.sort_values(
    ["Asset", "Date"]
).reset_index(drop=True)

assert not df.duplicated(["Asset", "Date"]).any()

assert set(df["Asset"].unique()) == set(ASSETS)


# ============================================================
# 4. Verify chronological feature alignment
# ============================================================

df["Expected_Feature_Date"] = (
    df.groupby("Asset")["Date"].shift(1)
)

df["Expected_Prior_Return"] = (
    df.groupby("Asset")[TARGET].shift(1)
)

eligible = (
    df["Common_Sample_Eligible"]
    .astype(str)
    .str.strip()
    .str.lower()
    .isin(["true", "1"])
)

prediction_data = df.loc[eligible].copy()

assert (
    prediction_data["Feature_As_Of_Date"]
    < prediction_data["Date"]
).all(), "Future-dated features detected."

assert (
    prediction_data["Feature_As_Of_Date"]
    == prediction_data["Expected_Feature_Date"]
).all(), "Feature dates do not match prior trading dates."

assert np.allclose(
    prediction_data["Prior_Return_1D"],
    prediction_data["Expected_Prior_Return"]
), "Prior returns are incorrectly aligned."

assert np.isfinite(
    prediction_data[FEATURES + [TARGET]]
    .to_numpy(dtype=float)
).all(), "Non-finite feature or target values detected."

assert (
    prediction_data.groupby("Date")["Asset"].nunique()
    == len(ASSETS)
).all(), "Assets have inconsistent trading dates."

prediction_data = prediction_data.drop(
    columns=[
        "Expected_Feature_Date",
        "Expected_Prior_Return"
    ]
)


# ============================================================
# 5. Chronological dataset partition
# ============================================================

prediction_data["Sample"] = "Unassigned"

prediction_data.loc[
    prediction_data["Date"] <= "2023-12-31",
    "Sample"
] = "Training"

prediction_data.loc[
    prediction_data["Date"].between(
        "2024-01-01", "2024-12-31"
    ),
    "Sample"
] = "Validation"

prediction_data.loc[
    prediction_data["Date"].between(
        "2025-01-01", "2025-12-31"
    ),
    "Sample"
] = "Testing"

assert not (
    prediction_data["Sample"] == "Unassigned"
).any()

sample_summary = (
    prediction_data
    .groupby(["Asset", "Sample"])
    .agg(
        Observations=("Date", "size"),
        Start_Date=("Date", "min"),
        End_Date=("Date", "max")
    )
    .reset_index()
)


# ============================================================
# 6. Construct benchmark forecasts
# ============================================================

# Keep the 2025 test period out of this stage.

development_data = prediction_data.loc[
    prediction_data["Sample"].isin(
        ["Training", "Validation"]
    )
].copy()

# Benchmark 1: Zero return

development_data["Zero_Return"] = 0.0


# Benchmark 2: Expanding historical mean
# shift(1) excludes the current target return.

development_data["Expanding_Historical_Mean"] = (
    development_data
    .groupby("Asset")[TARGET]
    .transform(
        lambda x: x.shift(1).expanding().mean()
    )
)


# Benchmark 3: Previous-day return

development_data["Previous_Day_Return"] = (
    development_data["Prior_Return_1D"]
)

BENCHMARKS = [
    "Zero_Return",
    "Expanding_Historical_Mean",
    "Previous_Day_Return"
]

validation_data = development_data.loc[
    development_data["Sample"] == "Validation"
].copy()

assert validation_data[BENCHMARKS].notna().all().all()


# ============================================================
# 7. Convert forecasts to long format
# ============================================================

predictions = validation_data.melt(
    id_vars=[
        "Date",
        "Feature_As_Of_Date",
        "Asset",
        "Sample",
        TARGET
    ],
    value_vars=BENCHMARKS,
    var_name="Model",
    value_name="Predicted_Return_Pct"
)

predictions["Forecast_Error"] = (
    predictions[TARGET]
    - predictions["Predicted_Return_Pct"]
)

predictions["Squared_Error"] = (
    predictions["Forecast_Error"] ** 2
)

predictions["Absolute_Error"] = (
    predictions["Forecast_Error"].abs()
)


# ============================================================
# 8. Evaluate benchmark performance
# ============================================================

evaluation_records = []

for asset, asset_data in validation_data.groupby("Asset"):

    actual = asset_data[TARGET].to_numpy()

    mean_forecast = (
        asset_data["Expanding_Historical_Mean"]
        .to_numpy()
    )

    benchmark_sse = np.sum(
        (actual - mean_forecast) ** 2
    )

    for model in BENCHMARKS:

        predicted = asset_data[model].to_numpy()

        errors = actual - predicted

        sse = np.sum(errors ** 2)

        rmse = np.sqrt(np.mean(errors ** 2))

        mae = np.mean(np.abs(errors))

        oos_r_squared = (
            1 - sse / benchmark_sse
            if benchmark_sse > 0
            else np.nan
        )

        direction_mask = (
            (actual != 0) & (predicted != 0)
        )

        if direction_mask.any():

            directional_accuracy = (
                np.mean(
                    np.sign(actual[direction_mask])
                    == np.sign(predicted[direction_mask])
                ) * 100
            )

        else:

            directional_accuracy = np.nan

        evaluation_records.append({
            "Asset": asset,
            "Model": model,
            "Sample": "Validation",
            "Observations": len(actual),
            "RMSE": rmse,
            "MAE": mae,
            "OOS_R_Squared_vs_Mean": oos_r_squared,
            "Directional_Accuracy_Pct": (
                directional_accuracy
            ),
            "Nonzero_Forecast_Pct": (
                np.mean(predicted != 0) * 100
            )
        })

evaluation = pd.DataFrame(evaluation_records)


# ============================================================
# 9. Save datasets
# ============================================================

prediction_data.to_csv(
    PROCESSED_DIR / "daily_prediction_dataset.csv",
    index=False
)

predictions.to_csv(
    PROCESSED_DIR / "daily_baseline_predictions.csv",
    index=False
)

evaluation.to_csv(
    PROCESSED_DIR / "daily_baseline_metrics.csv",
    index=False
)

sample_summary.to_csv(
    PROCESSED_DIR / "prediction_sample_summary.csv",
    index=False
)


# ============================================================
# 10. Diagnostics
# ============================================================

print("\nPredictive Dataset Shape:")
print(prediction_data.shape)

print("\nFeature Alignment Violations:")
print(
    (
        prediction_data["Feature_As_Of_Date"]
        >= prediction_data["Date"]
    ).sum()
)

print("\nSample Sizes:")
print(
    prediction_data.groupby("Asset")["Sample"]
    .value_counts()
    .unstack()
)

print("\nChronological Sample Boundaries:")
print(sample_summary.to_string(index=False))

print("\nValidation Benchmark RMSE:")
print(
    evaluation.pivot(
        index="Asset",
        columns="Model",
        values="RMSE"
    ).round(4)
)

print("\nValidation Benchmark MAE:")
print(
    evaluation.pivot(
        index="Asset",
        columns="Model",
        values="MAE"
    ).round(4)
)

print("\nOut-of-Sample R-Squared vs Historical Mean:")
print(
    evaluation.pivot(
        index="Asset",
        columns="Model",
        values="OOS_R_Squared_vs_Mean"
    ).round(4)
)

print("\nDirectional Accuracy (%):")
print(
    evaluation.pivot(
        index="Asset",
        columns="Model",
        values="Directional_Accuracy_Pct"
    ).round(2)
)

print("\nNonzero Forecast Coverage (%):")
print(
    evaluation.pivot(
        index="Asset",
        columns="Model",
        values="Nonzero_Forecast_Pct"
    ).round(2)
)

print("\nTest-period forecasts evaluated: 0")

print("\nPredictive benchmark analysis successfully completed.")


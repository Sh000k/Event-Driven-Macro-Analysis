from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.linear_model import LinearRegression, Ridge
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline


# ============================================================
# 1. Configuration
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"

TARGET = "Return_Pct"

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

FEATURE_SETS = {
    "Financial": FINANCIAL_FEATURES,
    "Full": FINANCIAL_FEATURES + MACRO_FEATURES
}

BASELINES = [
    "Zero_Return",
    "Expanding_Historical_Mean",
    "Previous_Day_Return"
]

ID_COLUMNS = [
    "Date",
    "Feature_As_Of_Date",
    "Asset",
    "Sample",
    TARGET
]


# ============================================================
# 2. Define candidate models
# ============================================================

MODEL_SPECS = {}

for feature_set in FEATURE_SETS:

    MODEL_SPECS[f"OLS_{feature_set}"] = {
        "Family": "OLS",
        "Feature_Set": feature_set,
        "Algorithm": "Linear Regression",
        "Alpha": None
    }

    for alpha in [10, 100, 1000]:

        MODEL_SPECS[f"Ridge_{alpha}_{feature_set}"] = {
            "Family": f"Ridge_{alpha}",
            "Feature_Set": feature_set,
            "Algorithm": "Ridge",
            "Alpha": alpha
        }

    MODEL_SPECS[f"RF_{feature_set}"] = {
        "Family": "Random Forest",
        "Feature_Set": feature_set,
        "Algorithm": "Random Forest",
        "Alpha": None
    }


# ============================================================
# 3. Model construction function
# ============================================================

def build_model(spec):

    if spec["Algorithm"] == "Linear Regression":

        return Pipeline([
            ("scaler", StandardScaler()),
            ("model", LinearRegression())
        ])

    elif spec["Algorithm"] == "Ridge":

        return Pipeline([
            ("scaler", StandardScaler()),
            ("model", Ridge(alpha=spec["Alpha"]))
        ])

    elif spec["Algorithm"] == "Random Forest":

        return RandomForestRegressor(
            n_estimators=120,
            max_depth=3,
            min_samples_leaf=30,
            max_features=1.0,
            random_state=42,
            n_jobs=-1
        )

    else:

        raise ValueError("Unknown model specification.")


# ============================================================
# 4. Walk-forward prediction function
# ============================================================

def walk_forward_asset(
    asset_data,
    model_name,
    evaluation_sample="Validation"
):

    spec = MODEL_SPECS[model_name]

    features = FEATURE_SETS[
        spec["Feature_Set"]
    ]

    asset_data = asset_data.sort_values("Date").copy()

    evaluation_data = asset_data.loc[
        asset_data["Sample"] == evaluation_sample
    ].copy()

    assert not evaluation_data.empty

    evaluation_data["Forecast_Month"] = (
        evaluation_data["Date"]
        .dt.to_period("M")
    )

    prediction_records = []
    audit_records = []

    for month, forecast_batch in evaluation_data.groupby(
        "Forecast_Month"
    ):

        first_forecast_date = (
            forecast_batch["Date"].min()
        )

        # Only observations available before the first
        # forecast date of this month may be used.

        training_data = asset_data.loc[
            asset_data["Date"] < first_forecast_date
        ].copy()

        assert len(training_data) >= 250

        last_training_date = (
            training_data["Date"].max()
        )

        earliest_feature_date = (
            forecast_batch["Feature_As_Of_Date"].min()
        )

        assert (
            last_training_date <= earliest_feature_date
        ), "Training information leakage detected."

        X_train = training_data[features]
        y_train = training_data[TARGET]

        X_forecast = forecast_batch[features]

        # Construct a fresh model each month.

        model = build_model(spec)

        model.fit(X_train, y_train)

        forecast = model.predict(X_forecast)

        batch_predictions = (
            forecast_batch[ID_COLUMNS].copy()
        )

        batch_predictions["Model"] = model_name

        batch_predictions["Predicted_Return_Pct"] = (
            forecast
        )

        prediction_records.append(batch_predictions)

        audit_records.append({
            "Asset": forecast_batch["Asset"].iloc[0],
            "Model": model_name,
            "Sample": evaluation_sample,
            "Forecast_Month": str(month),
            "Training_Observations": len(training_data),
            "Training_Start_Date": (
                training_data["Date"].min()
            ),
            "Training_End_Date": last_training_date,
            "First_Forecast_Date": first_forecast_date,
            "Earliest_Feature_Date": (
                earliest_feature_date
            ),
            "Forecast_Observations": len(forecast_batch)
        })

    predictions = pd.concat(
        prediction_records,
        ignore_index=True
    )

    audit = pd.DataFrame(audit_records)

    return predictions, audit


# ============================================================
# 5. Forecast evaluation function
# ============================================================

def evaluate_predictions(predictions):

    results = []

    for asset, asset_data in predictions.groupby("Asset"):

        benchmark = (
            asset_data.loc[
                asset_data["Model"]
                == "Expanding_Historical_Mean"
            ]
            .sort_values("Date")
        )

        benchmark_sse = np.sum(
            (
                benchmark[TARGET]
                - benchmark["Predicted_Return_Pct"]
            ) ** 2
        )

        for model_name, group in asset_data.groupby(
            "Model"
        ):

            group = group.sort_values("Date")

            assert np.array_equal(
                group["Date"].to_numpy(),
                benchmark["Date"].to_numpy()
            ), "Forecast samples are inconsistent."

            actual = group[TARGET].to_numpy()

            predicted = (
                group["Predicted_Return_Pct"]
                .to_numpy()
            )

            errors = actual - predicted

            direction_mask = (
                (actual != 0)
                & (predicted != 0)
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

            spec = MODEL_SPECS.get(model_name)

            results.append({
                "Asset": asset,
                "Model": model_name,
                "Sample": group["Sample"].iloc[0],
                "Model_Type": (
                    "Machine Learning"
                    if spec is not None
                    else "Benchmark"
                ),
                "Family": (
                    spec["Family"]
                    if spec is not None
                    else model_name
                ),
                "Feature_Set": (
                    spec["Feature_Set"]
                    if spec is not None
                    else "Benchmark"
                ),
                "Observations": len(group),
                "RMSE": np.sqrt(
                    np.mean(errors ** 2)
                ),
                "MAE": np.mean(np.abs(errors)),
                "OOS_R_Squared_vs_Mean": (
                    1 - np.sum(errors ** 2) / benchmark_sse
                    if benchmark_sse > 0
                    else np.nan
                ),
                "Directional_Accuracy_Pct": (
                    directional_accuracy
                ),
                "Nonzero_Forecast_Pct": (
                    np.mean(predicted != 0) * 100
                )
            })

    return pd.DataFrame(results)


# ============================================================
# 6. Model selection function
# ============================================================

def select_models(metrics):

    selection_records = []

    for asset, asset_metrics in metrics.groupby("Asset"):

        benchmark_metrics = asset_metrics.loc[
            asset_metrics["Model_Type"] == "Benchmark"
        ]

        ml_metrics = asset_metrics.loc[
            asset_metrics["Model_Type"] == "Machine Learning"
        ]

        best_benchmark = benchmark_metrics.loc[
            benchmark_metrics["RMSE"].idxmin()
        ]

        best_ml = ml_metrics.loc[
            ml_metrics["RMSE"].idxmin()
        ]

        # Select the model with the lowest validation RMSE.
        # Prefer simplicity if there is an exact tie.

        ml_outperforms = (
            best_ml["RMSE"] < best_benchmark["RMSE"]
        )

        selected = (
            best_ml
            if ml_outperforms
            else best_benchmark
        )

        improvement = (
            1
            - best_ml["RMSE"] / best_benchmark["RMSE"]
        ) * 100

        selection_records.append({
            "Asset": asset,
            "Best_Benchmark": best_benchmark["Model"],
            "Benchmark_RMSE": best_benchmark["RMSE"],
            "Best_ML_Model": best_ml["Model"],
            "ML_RMSE": best_ml["RMSE"],
            "ML_RMSE_Improvement_Pct": improvement,
            "Selected_Model": selected["Model"],
            "Selected_RMSE": selected["RMSE"],
            "Selection_Sample": "Validation"
        })

    return pd.DataFrame(selection_records)


# ============================================================
# 7. Main analysis
# ============================================================

def main():

    df = pd.read_csv(
        PROCESSED_DIR / "daily_prediction_dataset.csv",
        parse_dates=["Date", "Feature_As_Of_Date"]
    )

    # The 2025 test period is excluded from development.

    development_data = df.loc[
        df["Sample"].isin(
            ["Training", "Validation"]
        )
    ].copy()

    validation_data = development_data.loc[
        development_data["Sample"] == "Validation"
    ].copy()

    assert not development_data.duplicated(
        ["Asset", "Date"]
    ).any()

    assert (
        development_data["Feature_As_Of_Date"]
        < development_data["Date"]
    ).all()

    # ========================================================
    # 8. Load existing benchmark forecasts
    # ========================================================

    baseline_predictions = pd.read_csv(
        PROCESSED_DIR / "daily_baseline_predictions.csv",
        parse_dates=["Date", "Feature_As_Of_Date"]
    )

    assert set(
        baseline_predictions["Model"].unique()
    ) == set(BASELINES)

    assert (
        baseline_predictions["Sample"] == "Validation"
    ).all()

    assert len(baseline_predictions) == (
        len(validation_data) * len(BASELINES)
    )

    # Verify benchmark returns match the prediction dataset.

    alignment = baseline_predictions.merge(
        validation_data[ID_COLUMNS],
        on=[
            "Date",
            "Feature_As_Of_Date",
            "Asset",
            "Sample"
        ],
        how="left",
        suffixes=("", "_Expected"),
        validate="many_to_one",
        indicator=True
    )

    assert (alignment["_merge"] == "both").all()

    assert np.allclose(
        alignment[TARGET],
        alignment[f"{TARGET}_Expected"]
    )

    baseline_predictions = baseline_predictions[
        ID_COLUMNS
        + ["Model", "Predicted_Return_Pct"]
    ].copy()

    # ========================================================
    # 9. Estimate candidate models
    # ========================================================

    all_predictions = [baseline_predictions]
    all_audits = []

    for asset, asset_data in development_data.groupby(
        "Asset"
    ):

        print(f"\nEstimating models for {asset}...")

        for model_name in MODEL_SPECS:

            predictions, audit = walk_forward_asset(
                asset_data,
                model_name,
                evaluation_sample="Validation"
            )

            all_predictions.append(predictions)
            all_audits.append(audit)

    forecast_results = pd.concat(
        all_predictions,
        ignore_index=True
    )

    fit_audit = pd.concat(
        all_audits,
        ignore_index=True
    )

    assert not forecast_results.duplicated(
        ["Asset", "Date", "Model"]
    ).any()

    assert np.isfinite(
        forecast_results["Predicted_Return_Pct"]
    ).all()

    assert (
        forecast_results["Sample"] == "Validation"
    ).all()

    # ========================================================
    # 10. Evaluate all forecasts
    # ========================================================

    metrics = evaluate_predictions(forecast_results)

    selection = select_models(metrics)

    # ========================================================
    # 11. Compare macro and financial feature sets
    # ========================================================

    ml_metrics = metrics.loc[
        metrics["Model_Type"] == "Machine Learning"
    ].copy()

    feature_comparison = (
        ml_metrics.pivot(
            index=["Asset", "Family"],
            columns="Feature_Set",
            values="RMSE"
        )
        .reset_index()
    )

    feature_comparison["Macro_RMSE_Improvement_Pct"] = (
        1
        - feature_comparison["Full"]
        / feature_comparison["Financial"]
    ) * 100

    # ========================================================
    # 12. Save datasets
    # ========================================================

    forecast_results.to_csv(
        PROCESSED_DIR / "regression_validation_predictions.csv",
        index=False
    )

    metrics.to_csv(
        PROCESSED_DIR / "regression_validation_metrics.csv",
        index=False
    )

    selection.to_csv(
        PROCESSED_DIR / "regression_model_selection.csv",
        index=False
    )

    feature_comparison.to_csv(
        PROCESSED_DIR / "regression_macro_feature_comparison.csv",
        index=False
    )

    fit_audit.to_csv(
        PROCESSED_DIR / "regression_fit_audit.csv",
        index=False
    )

    # ========================================================
    # 13. Diagnostics
    # ========================================================

    print("\nCandidate Machine Learning Specifications:")
    print(len(MODEL_SPECS))

    print("\nTotal Model Specifications Including Benchmarks:")
    print(forecast_results["Model"].nunique())

    print("\nForecast Dataset Shape:")
    print(forecast_results.shape)

    print("\nTotal Model Fits:")
    print(len(fit_audit))

    print("\nTraining Alignment Violations:")
    print(
        (
            fit_audit["Training_End_Date"]
            > fit_audit["Earliest_Feature_Date"]
        ).sum()
    )

    print("\nValidation RMSE:")
    print(
        metrics.pivot(
            index="Asset",
            columns="Model",
            values="RMSE"
        ).round(4).to_string()
    )

    print("\nOut-of-Sample R-Squared vs Historical Mean:")
    print(
        metrics.pivot(
            index="Asset",
            columns="Model",
            values="OOS_R_Squared_vs_Mean"
        ).round(4).to_string()
    )

    print("\nBest Model Selection by Asset:")
    print(selection.round(4).to_string(index=False))

    print("\nIncremental Macroeconomic Feature Performance:")
    print(
        feature_comparison.round(4).to_string(index=False)
    )

    print("\nDirectional Accuracy (%):")
    print(
        metrics.pivot(
            index="Asset",
            columns="Model",
            values="Directional_Accuracy_Pct"
        ).round(2).to_string()
    )

    print("\nTest-period forecasts evaluated: 0")

    print("\nDaily return prediction successfully completed.")


if __name__ == "__main__":

    main()
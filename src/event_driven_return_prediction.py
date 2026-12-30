from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline


# ============================================================
# 1. Configuration
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"

ASSETS = ["SPY", "QQQ", "TLT", "GLD", "USO", "UUP"]

REPORTS = {
    "Inflation": [
        "Headline CPI",
        "Core CPI"
    ],
    "Labour Market": [
        "NFP",
        "Unemployment",
        "AHE"
    ]
}

TARGET = "Target_Return_Pct"

RIDGE_ALPHA = 20

MIN_TRAIN_EVENTS = 20

MODELS = [
    "Zero_Return",
    "Expanding_Event_Mean",
    "Ridge_Response_Only",
    "Ridge_Surprises_Only",
    "Ridge_Combined"
]

ID_COLUMNS = [
    "Report",
    "Asset",
    "Signal_Date",
    "Entry_Date",
    "Target_End_Date",
    "Sample",
    TARGET
]


# ============================================================
# 2. Construct event-driven prediction dataset
# ============================================================

def construct_event_dataset():

    source = pd.read_csv(
        PROCESSED_DIR / "unified_economic_event_returns.csv",
        parse_dates=[
            "Release_Date",
            "Event_Trading_Date"
        ]
    )

    market = pd.read_csv(
        PROCESSED_DIR / "market_returns.csv",
        parse_dates=["Date"]
    )

    market = (
        market.sort_values("Date")
        .reset_index(drop=True)
    )

    assert not market["Date"].duplicated().any()

    required_columns = [
        "Release_Date",
        "Event_Trading_Date",
        "Indicator",
        "Scaled_Surprise",
        "Other_Events_Same_Day"
    ]

    missing_columns = [
        col for col in required_columns
        if col not in source.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing event dataset columns: {missing_columns}"
        )

    relevant_indicators = [
        indicator
        for indicators in REPORTS.values()
        for indicator in indicators
    ]

    source = source.loc[
        source["Indicator"].isin(relevant_indicators)
    ].copy()

    source["Other_Events_Same_Day"] = pd.to_numeric(
        source["Other_Events_Same_Day"],
        errors="raise"
    )

    # Release must occur on a trading day.
    # Exclude other same-day macro announcements.

    source = source.loc[
        (
            source["Release_Date"]
            == source["Event_Trading_Date"]
        )
        & (
            source["Other_Events_Same_Day"] == 0
        )
    ].copy()

    source["Scaled_Surprise"] = pd.to_numeric(
        source["Scaled_Surprise"],
        errors="raise"
    )

    # The economic surprise should be identical across assets.

    surprise_consistency = (
        source.groupby(
            ["Release_Date", "Indicator"]
        )["Scaled_Surprise"]
        .nunique()
    )

    assert (
        surprise_consistency <= 1
    ).all(), "Inconsistent economic surprise values."

    source = source.drop_duplicates(
        ["Release_Date", "Indicator"]
    )

    # Each report date must contain its complete set
    # of simultaneously released surprise variables.

    surprise_table = source.pivot(
        index="Release_Date",
        columns="Indicator",
        values="Scaled_Surprise"
    )

    trading_index = {
        date: index
        for index, date in enumerate(market["Date"])
    }

    records = []

    for report, indicators in REPORTS.items():

        report_data = (
            surprise_table[indicators]
            .dropna()
            .sort_index()
        )

        for signal_date, surprise_values in report_data.iterrows():

            # Exclude the pandemic year from modelling.

            if signal_date.year < 2021:
                continue

            if signal_date not in trading_index:
                continue

            position = trading_index[signal_date]

            # We need observations through T+3.

            if position + 3 >= len(market):
                continue

            entry_date = market.loc[
                position + 1, "Date"
            ]

            target_end_date = market.loc[
                position + 3, "Date"
            ]

            # Preserve chronological sample boundaries.

            if (
                signal_date.year <= 2023
                and target_end_date.year <= 2023
            ):

                sample = "Training"

            elif (
                signal_date.year == 2024
                and target_end_date.year == 2024
            ):

                sample = "Validation"

            elif (
                signal_date.year == 2025
                and target_end_date.year == 2025
            ):

                sample = "Testing"

            else:

                # Exclude targets that span sample boundaries.

                continue

            for asset in ASSETS:

                return_column = f"{asset}_Daily_Return"

                event_day_return = market.loc[
                    position,
                    return_column
                ]

                holding_returns = market.loc[
                    position + 2:position + 3,
                    return_column
                ].to_numpy(dtype=float)

                assert len(holding_returns) == 2

                assert np.isfinite(
                    holding_returns
                ).all()

                # Original market returns are percentages.

                target_return = (
                    np.prod(
                        1 + holding_returns / 100
                    ) - 1
                ) * 100

                record = {
                    "Report": report,
                    "Asset": asset,
                    "Signal_Date": signal_date,
                    "Entry_Date": entry_date,
                    "Target_End_Date": target_end_date,
                    "Sample": sample,
                    "Event_Day_Return_Pct": event_day_return,
                    TARGET: target_return
                }

                for indicator in indicators:

                    record[indicator] = (
                        surprise_values[indicator]
                    )

                records.append(record)

    dataset = pd.DataFrame(records)

    dataset = dataset.sort_values(
        ["Report", "Asset", "Signal_Date"]
    ).reset_index(drop=True)

    assert not dataset.duplicated(
        ["Report", "Asset", "Signal_Date"]
    ).any()

    assert (
        dataset["Signal_Date"] < dataset["Entry_Date"]
    ).all()

    assert (
        dataset["Entry_Date"] < dataset["Target_End_Date"]
    ).all()

    return dataset


# ============================================================
# 3. Construct Ridge models
# ============================================================

def build_ridge():

    return Pipeline([
        ("scaler", StandardScaler()),
        ("model", Ridge(alpha=RIDGE_ALPHA))
    ])


# ============================================================
# 4. Sequential event forecasting
# ============================================================

def forecast_event_group(
    group,
    evaluation_sample="Validation"
):

    group = group.sort_values("Signal_Date").copy()

    report = group["Report"].iloc[0]

    surprise_features = REPORTS[report]

    response_features = [
        "Event_Day_Return_Pct"
    ]

    model_features = {
        "Ridge_Response_Only": response_features,
        "Ridge_Surprises_Only": surprise_features,
        "Ridge_Combined": (
            surprise_features + response_features
        )
    }

    required_numeric = (
        surprise_features
        + response_features
        + [TARGET]
    )

    assert np.isfinite(
        group[required_numeric].to_numpy(dtype=float)
    ).all()

    evaluation_data = group.loc[
        group["Sample"] == evaluation_sample
    ]

    prediction_records = []
    audit_records = []

    for _, event in evaluation_data.iterrows():

        signal_date = event["Signal_Date"]

        # A previous event's target must be fully realised
        # before it is eligible for model training.

        training = group.loc[
            group["Target_End_Date"] < signal_date
        ].copy()

        if len(training) < MIN_TRAIN_EVENTS:

            raise ValueError(
                f"Insufficient training events for "
                f"{report}, {event['Asset']}, "
                f"{signal_date.date()}: {len(training)}"
            )

        last_target_date = (
            training["Target_End_Date"].max()
        )

        assert last_target_date < signal_date

        forecasts = {
            "Zero_Return": 0.0,
            "Expanding_Event_Mean": (
                training[TARGET].mean()
            )
        }

        # Refit the models immediately before each forecast.

        for model_name, features in model_features.items():

            model = build_ridge()

            X_train = training[features]

            y_train = training[TARGET]

            # Construct a single-row forecast input.

            X_forecast = pd.DataFrame(
                [event[features].to_dict()],
                columns=features
            ).astype(float)

            model.fit(X_train, y_train)

            forecasts[model_name] = float(
                model.predict(X_forecast)[0]
            )

            audit_records.append({
                "Report": report,
                "Asset": event["Asset"],
                "Model": model_name,
                "Sample": evaluation_sample,
                "Signal_Date": signal_date,
                "Training_Events": len(training),
                "Last_Training_Target_Date": last_target_date
            })

        for model_name, prediction in forecasts.items():

            record = {
                column: event[column]
                for column in ID_COLUMNS
            }

            record["Model"] = model_name

            record["Predicted_Return_Pct"] = prediction

            prediction_records.append(record)

    return (
        pd.DataFrame(prediction_records),
        pd.DataFrame(audit_records)
    )


# ============================================================
# 5. Forecast evaluation
# ============================================================

def evaluate_event_forecasts(predictions):

    records = []

    for (report, asset), group in predictions.groupby(
        ["Report", "Asset"]
    ):

        benchmark = group.loc[
            group["Model"] == "Expanding_Event_Mean"
        ].sort_values("Signal_Date")

        benchmark_sse = np.sum(
            (
                benchmark[TARGET]
                - benchmark["Predicted_Return_Pct"]
            ) ** 2
        )

        for model_name, model_data in group.groupby(
            "Model"
        ):

            model_data = model_data.sort_values(
                "Signal_Date"
            )

            assert np.array_equal(
                model_data["Signal_Date"].to_numpy(),
                benchmark["Signal_Date"].to_numpy()
            )

            actual = model_data[TARGET].to_numpy()

            predicted = model_data[
                "Predicted_Return_Pct"
            ].to_numpy()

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

            records.append({
                "Report": report,
                "Asset": asset,
                "Model": model_name,
                "Sample": model_data["Sample"].iloc[0],
                "Observations": len(model_data),
                "RMSE": np.sqrt(
                    np.mean(errors ** 2)
                ),
                "MAE": np.mean(np.abs(errors)),
                "OOS_R_Squared_vs_Event_Mean": (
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

    return pd.DataFrame(records)


# ============================================================
# 6. Main analysis
# ============================================================

def main():

    dataset = construct_event_dataset()

    # Do not evaluate 2025 during model development.

    development = dataset.loc[
        dataset["Sample"].isin(
            ["Training", "Validation"]
        )
    ].copy()

    all_predictions = []
    all_audits = []

    for (report, asset), group in development.groupby(
        ["Report", "Asset"]
    ):

        print(f"Forecasting {report} — {asset}...")

        predictions, audit = forecast_event_group(
            group,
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

    assert (
        forecast_results["Sample"] == "Validation"
    ).all()

    assert not forecast_results.duplicated(
        ["Report", "Asset", "Signal_Date", "Model"]
    ).any()

    assert np.isfinite(
        forecast_results["Predicted_Return_Pct"]
    ).all()

    metrics = evaluate_event_forecasts(
        forecast_results
    )

    # ========================================================
    # 7. Compare incremental economic surprise information
    # ========================================================

    comparison = (
        metrics.pivot(
            index=["Report", "Asset"],
            columns="Model",
            values="RMSE"
        )
        .reset_index()
    )

    comparison["Surprise_Incremental_Improvement_Pct"] = (
        1
        - comparison["Ridge_Combined"]
        / comparison["Ridge_Response_Only"]
    ) * 100

    comparison["Combined_vs_Event_Mean_Improvement_Pct"] = (
        1
        - comparison["Ridge_Combined"]
        / comparison["Expanding_Event_Mean"]
    ) * 100

    # ========================================================
    # 8. Report sample sizes
    # ========================================================

    unique_events = dataset.drop_duplicates(
        ["Report", "Signal_Date"]
    )

    sample_summary = (
        unique_events.groupby(
            ["Report", "Sample"]
        )
        .agg(
            Events=("Signal_Date", "size"),
            Start_Date=("Signal_Date", "min"),
            End_Date=("Signal_Date", "max")
        )
        .reset_index()
    )

    # ========================================================
    # 9. Save datasets
    # ========================================================

    dataset.to_csv(
        PROCESSED_DIR / "event_prediction_dataset.csv",
        index=False
    )

    forecast_results.to_csv(
        PROCESSED_DIR / "event_validation_predictions.csv",
        index=False
    )

    metrics.to_csv(
        PROCESSED_DIR / "event_validation_metrics.csv",
        index=False
    )

    comparison.to_csv(
        PROCESSED_DIR / "event_predictor_comparison.csv",
        index=False
    )

    fit_audit.to_csv(
        PROCESSED_DIR / "event_forecast_fit_audit.csv",
        index=False
    )

    sample_summary.to_csv(
        PROCESSED_DIR / "event_prediction_sample_summary.csv",
        index=False
    )

    # ========================================================
    # 10. Diagnostics
    # ========================================================

    print("\nEvent Prediction Dataset Shape:")
    print(dataset.shape)

    print("\nUnique Events by Report and Sample:")
    print(
        unique_events.groupby("Report")["Sample"]
        .value_counts()
        .unstack(fill_value=0)
    )

    print("\nChronological Sample Summary:")
    print(sample_summary.to_string(index=False))

    print("\nForecast Dataset Shape:")
    print(forecast_results.shape)

    print("\nTotal Ridge Model Fits:")
    print(len(fit_audit))

    print("\nMinimum Training Events:")
    print(
        fit_audit.groupby("Report")["Training_Events"]
        .min()
    )

    print("\nTraining Target Leakage Violations:")
    print(
        (
            fit_audit["Last_Training_Target_Date"]
            >= fit_audit["Signal_Date"]
        ).sum()
    )

    print("\nExecution Alignment Violations:")
    print(
        (
            dataset["Signal_Date"] >= dataset["Entry_Date"]
        ).sum()
    )

    print("\nValidation RMSE:")
    print(
        metrics.pivot(
            index=["Report", "Asset"],
            columns="Model",
            values="RMSE"
        ).round(4).to_string()
    )

    print("\nIncremental Economic Surprise Performance:")
    print(comparison.round(4).to_string(index=False))

    print("\nOut-of-Sample R-Squared:")
    print(
        metrics.pivot(
            index=["Report", "Asset"],
            columns="Model",
            values="OOS_R_Squared_vs_Event_Mean"
        ).round(4).to_string()
    )

    print("\nDirectional Accuracy (%):")
    print(
        metrics.pivot(
            index=["Report", "Asset"],
            columns="Model",
            values="Directional_Accuracy_Pct"
        ).round(2).to_string()
    )

    print("\nTest-period forecasts evaluated: 0")

    print("\nEvent-driven return forecasting successfully completed.")


if __name__ == "__main__":

    main()
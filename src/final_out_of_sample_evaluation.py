from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm

from statsmodels.stats.multitest import multipletests

import daily_return_prediction as reg
import daily_direction_prediction as cls
import event_driven_return_prediction as event
import strategy_backtesting as bt


# ============================================================
# 1. Configuration
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"

TEST_SAMPLE = "Testing"

TEST_YEAR = 2025

HAC_LAGS = 5

PRIMARY_COST_BPS = 10


# ============================================================
# 2. Load daily predictive dataset
# ============================================================

def load_daily_dataset():

    df = pd.read_csv(
        PROCESSED_DIR / "daily_prediction_dataset.csv",
        parse_dates=[
            "Date",
            "Feature_As_Of_Date"
        ]
    )

    df["Actual_Up"] = (
        df["Return_Pct"] > 0
    ).astype(int)

    assert not df.duplicated(
        ["Asset", "Date"]
    ).any()

    return df.sort_values(
        ["Asset", "Date"]
    ).reset_index(drop=True)


# ============================================================
# 3. Generate regression benchmarks
# ============================================================

def regression_test_baselines(group):

    data = group.sort_values("Date").copy()

    data["Zero_Return"] = 0.0

    data["Expanding_Historical_Mean"] = (
        data["Return_Pct"]
        .shift(1)
        .expanding()
        .mean()
    )

    data["Previous_Day_Return"] = (
        data["Prior_Return_1D"]
    )

    testing = data.loc[
        data["Sample"] == TEST_SAMPLE
    ]

    return testing.melt(
        id_vars=reg.ID_COLUMNS,
        value_vars=reg.BASELINES,
        var_name="Model",
        value_name="Predicted_Return_Pct"
    )


# ============================================================
# 4. Final daily regression evaluation
# ============================================================

def evaluate_regression_test(
    df,
    selection
):

    model_map = (
        selection.set_index("Asset")["Best_ML_Model"]
        .to_dict()
    )

    all_predictions = []
    all_audits = []

    for asset, group in df.groupby("Asset"):

        print(f"Testing regression models: {asset}")

        baseline = regression_test_baselines(group)

        candidate = model_map[asset]

        predictions, audit = reg.walk_forward_asset(
            group,
            candidate,
            evaluation_sample=TEST_SAMPLE
        )

        all_predictions.extend([
            baseline,
            predictions
        ])

        all_audits.append(audit)

    predictions = pd.concat(
        all_predictions,
        ignore_index=True
    )

    metrics = reg.evaluate_predictions(predictions)

    audit = pd.concat(
        all_audits,
        ignore_index=True
    )

    return predictions, metrics, audit


# ============================================================
# 5. Final classification evaluation
# ============================================================

def evaluate_classification_test(
    df,
    selection
):

    model_map = (
        selection.set_index("Asset")["Best_Classifier"]
        .to_dict()
    )

    all_predictions = []
    all_audits = []

    for asset, group in df.groupby("Asset"):

        print(f"Testing classification models: {asset}")

        baseline = cls.build_directional_baselines(
            group,
            evaluation_sample=TEST_SAMPLE
        )

        candidate = model_map[asset]

        predictions, audit = cls.walk_forward_classifier(
            group,
            candidate,
            evaluation_sample=TEST_SAMPLE
        )

        all_predictions.extend([
            baseline,
            predictions
        ])

        all_audits.append(audit)

    predictions = pd.concat(
        all_predictions,
        ignore_index=True
    )

    metrics = cls.evaluate_classifiers(predictions)

    audit = pd.concat(
        all_audits,
        ignore_index=True
    )

    return predictions, metrics, audit


# ============================================================
# 6. Compare frozen model selections
# ============================================================

def compare_frozen_models(
    metrics,
    selection,
    metric_column,
    candidate_column,
    validation_loss_column
):

    records = []

    for _, row in selection.iterrows():

        asset = row["Asset"]

        asset_metrics = (
            metrics.loc[metrics["Asset"] == asset]
            .set_index("Model")
        )

        selected_model = row["Selected_Model"]

        candidate_model = row[candidate_column]

        benchmark_model = row["Best_Benchmark"]

        selected_loss = asset_metrics.loc[
            selected_model,
            metric_column
        ]

        candidate_loss = asset_metrics.loc[
            candidate_model,
            metric_column
        ]

        benchmark_loss = asset_metrics.loc[
            benchmark_model,
            metric_column
        ]

        records.append({
            "Asset": asset,
            "Selected_Model": selected_model,
            "Best_Validation_Candidate": candidate_model,
            "Fixed_Benchmark": benchmark_model,
            "Validation_Selected_Loss": (
                row[validation_loss_column]
            ),
            "Test_Selected_Loss": selected_loss,
            "Test_Candidate_Loss": candidate_loss,
            "Test_Benchmark_Loss": benchmark_loss,
            "Candidate_Improvement_Pct": (
                1 - candidate_loss / benchmark_loss
            ) * 100,
            "Selected_Improvement_Pct": (
                1 - selected_loss / benchmark_loss
            ) * 100
        })

    return pd.DataFrame(records)


# ============================================================
# 7. HAC mean differential testing
# ============================================================

def hac_mean_test(differential):

    differential = np.asarray(
        differential,
        dtype=float
    )

    assert np.isfinite(differential).all()

    if (
        len(differential) <= HAC_LAGS
        or np.std(differential, ddof=1) == 0
    ):

        return {
            "Observations": len(differential),
            "Mean_Differential": differential.mean(),
            "HAC_Standard_Error": np.nan,
            "CI_Lower_95": np.nan,
            "CI_Upper_95": np.nan,
            "P_Value": np.nan
        }

    X = np.ones(
        (len(differential), 1)
    )

    model = sm.OLS(
        differential,
        X
    ).fit(
        cov_type="HAC",
        cov_kwds={"maxlags": HAC_LAGS},
        use_t=True
    )

    confidence_interval = np.asarray(
        model.conf_int()
    )[0]

    return {
        "Observations": len(differential),
        "Mean_Differential": float(model.params[0]),
        "HAC_Standard_Error": float(model.bse[0]),
        "CI_Lower_95": confidence_interval[0],
        "CI_Upper_95": confidence_interval[1],
        "P_Value": float(model.pvalues[0])
    }


def holm_adjust(results):

    results = results.copy()

    results["Holm_Adjusted_P"] = np.nan

    valid = results["P_Value"].notna()

    if valid.any():

        results.loc[
            valid, "Holm_Adjusted_P"
        ] = multipletests(
            results.loc[valid, "P_Value"],
            method="holm"
        )[1]

    return results


# ============================================================
# 8. Paired forecast-loss comparisons
# ============================================================

def forecast_loss_tests(
    predictions,
    selection,
    forecast_type
):

    records = []

    if forecast_type == "Regression":

        candidate_column = "Best_ML_Model"
        actual_column = "Return_Pct"
        prediction_column = "Predicted_Return_Pct"

    else:

        candidate_column = "Best_Classifier"
        actual_column = "Actual_Up"
        prediction_column = "Probability_Up"

    for _, row in selection.iterrows():

        asset = row["Asset"]

        group = predictions.loc[
            predictions["Asset"] == asset
        ]

        candidate = group.loc[
            group["Model"] == row[candidate_column]
        ].sort_values("Date")

        benchmark = group.loc[
            group["Model"] == row["Best_Benchmark"]
        ].sort_values("Date")

        assert np.array_equal(
            candidate["Date"].to_numpy(),
            benchmark["Date"].to_numpy()
        )

        assert np.allclose(
            candidate[actual_column],
            benchmark[actual_column]
        )

        actual = candidate[
            actual_column
        ].to_numpy()

        model_loss = (
            actual
            - candidate[prediction_column].to_numpy()
        ) ** 2

        benchmark_loss = (
            actual
            - benchmark[prediction_column].to_numpy()
        ) ** 2

        differential = benchmark_loss - model_loss

        test_result = hac_mean_test(differential)

        records.append({
            "Forecast_Type": forecast_type,
            "Asset": asset,
            "Candidate_Model": row[candidate_column],
            "Benchmark_Model": row["Best_Benchmark"],
            **test_result
        })

    return pd.DataFrame(records)


# ============================================================
# 9. Event-driven test forecasts
# ============================================================

def evaluate_event_test():

    dataset = pd.read_csv(
        PROCESSED_DIR / "event_prediction_dataset.csv",
        parse_dates=[
            "Signal_Date",
            "Entry_Date",
            "Target_End_Date"
        ]
    )

    all_predictions = []
    all_audits = []

    for (report, asset), group in dataset.groupby(
        ["Report", "Asset"]
    ):

        print(f"Testing event models: {report} — {asset}")

        forecasts, audit = event.forecast_event_group(
            group,
            evaluation_sample=TEST_SAMPLE
        )

        if not forecasts.empty:

            all_predictions.append(forecasts)
            all_audits.append(audit)

    predictions = pd.concat(
        all_predictions,
        ignore_index=True
    )

    metrics = event.evaluate_event_forecasts(
        predictions
    )

    audit = pd.concat(
        all_audits,
        ignore_index=True
    )

    return predictions, metrics, audit


# ============================================================
# 10. Executable forecast evaluation
# ============================================================

def evaluate_execution_forecasts(
    forecasts,
    execution_dataset
):

    records = []

    for asset, group in forecasts.groupby("Asset"):

        history = execution_dataset.loc[
            execution_dataset["Asset"] == asset
        ]

        actual = group[bt.TARGET].to_numpy()

        predicted = group[
            "Predicted_Return_Pct"
        ].to_numpy()

        probability = group[
            "Probability_Up"
        ].to_numpy()

        actual_up = (actual > 0).astype(int)

        historical_means = []
        historical_probabilities = []

        for signal_date in group["Signal_Date"]:

            available = history.loc[
                history["Exit_Date"] <= signal_date
            ]

            historical_means.append(
                available[bt.TARGET].mean()
            )

            historical_probabilities.append(
                (available[bt.TARGET] > 0).mean()
            )

        historical_means = np.asarray(
            historical_means
        )

        historical_probabilities = np.asarray(
            historical_probabilities
        )

        mse = np.mean(
            (actual - predicted) ** 2
        )

        benchmark_mse = np.mean(
            (actual - historical_means) ** 2
        )

        brier = np.mean(
            (actual_up - probability) ** 2
        )

        benchmark_brier = np.mean(
            (
                actual_up - historical_probabilities
            ) ** 2
        )

        records.append({
            "Asset": asset,
            "Observations": len(group),
            "Regression_Model": (
                group["Regression_Model"].iloc[0]
            ),
            "Classification_Model": (
                group["Classification_Model"].iloc[0]
            ),
            "Executable_RMSE": np.sqrt(mse),
            "Executable_Mean_Benchmark_RMSE": (
                np.sqrt(benchmark_mse)
            ),
            "Executable_OOS_R_Squared": (
                1 - mse / benchmark_mse
                if benchmark_mse > 0
                else np.nan
            ),
            "Executable_Brier": brier,
            "Executable_Historical_Brier": benchmark_brier,
            "Executable_Brier_Skill": (
                1 - brier / benchmark_brier
                if benchmark_brier > 0
                else np.nan
            )
        })

    return pd.DataFrame(records)


# ============================================================
# 11. Daily strategy return differential tests
# ============================================================

def evaluate_strategy_robustness(backtests):

    primary = backtests.loc[
        backtests["Cost_BPS"] == PRIMARY_COST_BPS
    ]

    benchmark = primary.loc[
        primary["Strategy"] == "Equal_Weight_Long"
    ].sort_values("Date")

    records = []

    for strategy in [
        "Daily_Regression",
        "Daily_Classification"
    ]:

        group = primary.loc[
            primary["Strategy"] == strategy
        ].sort_values("Date")

        assert np.array_equal(
            group["Date"].to_numpy(),
            benchmark["Date"].to_numpy()
        )

        differential = (
            group["Net_Return_Pct"].to_numpy()
            - benchmark["Net_Return_Pct"].to_numpy()
        )

        result = hac_mean_test(differential)

        records.append({
            "Strategy": strategy,
            "Benchmark": "Equal_Weight_Long",
            "Cost_BPS": PRIMARY_COST_BPS,
            **result
        })

    return holm_adjust(
        pd.DataFrame(records)
    )


# ============================================================
# 12. Main final evaluation
# ============================================================

def main():

    df = load_daily_dataset()

    regression_selection = pd.read_csv(
        PROCESSED_DIR / "regression_model_selection.csv"
    )

    classifier_selection = pd.read_csv(
        PROCESSED_DIR / "classification_model_selection.csv"
    )

    assert (
        regression_selection["Selection_Sample"]
        == "Validation"
    ).all()

    assert (
        classifier_selection["Selection_Sample"]
        == "Validation"
    ).all()

    # --------------------------------------------
    # Daily regression
    # --------------------------------------------

    reg_predictions, reg_metrics, reg_audit = (
        evaluate_regression_test(
            df,
            regression_selection
        )
    )

    reg_comparison = compare_frozen_models(
        reg_metrics,
        regression_selection,
        metric_column="RMSE",
        candidate_column="Best_ML_Model",
        validation_loss_column="Selected_RMSE"
    )

    # --------------------------------------------
    # Daily classification
    # --------------------------------------------

    cls_predictions, cls_metrics, cls_audit = (
        evaluate_classification_test(
            df,
            classifier_selection
        )
    )

    cls_comparison = compare_frozen_models(
        cls_metrics,
        classifier_selection,
        metric_column="Brier_Score",
        candidate_column="Best_Classifier",
        validation_loss_column="Selected_Brier"
    )

    # --------------------------------------------
    # Forecast loss robustness
    # --------------------------------------------

    reg_tests = forecast_loss_tests(
        reg_predictions,
        regression_selection,
        "Regression"
    )

    cls_tests = forecast_loss_tests(
        cls_predictions,
        classifier_selection,
        "Classification"
    )

    forecast_robustness = holm_adjust(
        pd.concat(
            [reg_tests, cls_tests],
            ignore_index=True
        )
    )

    # --------------------------------------------
    # Event forecasts
    # --------------------------------------------

    event_predictions, event_metrics, event_audit = (
        evaluate_event_test()
    )

    # --------------------------------------------
    # Executable daily forecasts
    # --------------------------------------------

    execution_dataset = (
        bt.construct_daily_execution_dataset(df)
    )

    daily_forecasts, execution_audit = (
        bt.forecast_daily_execution(
            execution_dataset,
            regression_selection,
            classifier_selection,
            evaluation_sample=TEST_SAMPLE
        )
    )

    execution_metrics = evaluate_execution_forecasts(
        daily_forecasts,
        execution_dataset
    )

    # --------------------------------------------
    # Portfolio backtesting
    # --------------------------------------------

    market = bt.load_market_returns()

    backtest_results, backtest_summary, weights = (
        bt.run_backtests(
            daily_forecasts,
            event_predictions,
            market,
            year=TEST_YEAR
        )
    )

    strategy_robustness = evaluate_strategy_robustness(
        backtest_results
    )

    # --------------------------------------------
    # Compare validation and testing performance
    # --------------------------------------------

    validation_summary = pd.read_csv(
        PROCESSED_DIR / "backtest_validation_summary.csv"
    )

    performance_comparison = validation_summary.merge(
        backtest_summary,
        on=["Strategy", "Cost_BPS"],
        how="inner",
        suffixes=("_2024", "_2025"),
        validate="one_to_one"
    )

    performance_comparison[
        "Return_Change_PP"
    ] = (
        performance_comparison[
            "Cumulative_Return_Pct_2025"
        ]
        - performance_comparison[
            "Cumulative_Return_Pct_2024"
        ]
    )

    # --------------------------------------------
    # Final timing checks
    # --------------------------------------------

    daily_violations = (
        (
            reg_audit["Training_End_Date"]
            > reg_audit["Earliest_Feature_Date"]
        ).sum()
        +
        (
            cls_audit["Training_End_Date"]
            > cls_audit["Earliest_Feature_Date"]
        ).sum()
    )

    event_violations = (
        event_audit["Last_Training_Target_Date"]
        >= event_audit["Signal_Date"]
    ).sum()

    execution_violations = (
        execution_audit["Last_Training_Exit"]
        > execution_audit["First_Signal_Date"]
    ).sum()

    assert daily_violations == 0
    assert event_violations == 0
    assert execution_violations == 0

    for predictions in [
        reg_predictions,
        cls_predictions,
        event_predictions,
        daily_forecasts
    ]:

        assert (
            predictions["Sample"] == TEST_SAMPLE
        ).all()

    fit_audit = pd.concat(
        [
            reg_audit.assign(Stage="Regression"),
            cls_audit.assign(Stage="Classification"),
            event_audit.assign(Stage="Event"),
            execution_audit.assign(Stage="Execution")
        ],
        ignore_index=True,
        sort=False
    )

    # ========================================================
    # 13. Save final research datasets
    # ========================================================

    outputs = {
        "regression_test_predictions.csv": reg_predictions,
        "regression_test_metrics.csv": reg_metrics,
        "regression_test_comparison.csv": reg_comparison,
        "classification_test_predictions.csv": cls_predictions,
        "classification_test_metrics.csv": cls_metrics,
        "classification_test_comparison.csv": cls_comparison,
        "final_forecast_loss_tests.csv": forecast_robustness,
        "event_test_predictions.csv": event_predictions,
        "event_test_metrics.csv": event_metrics,
        "daily_execution_test_forecasts.csv": daily_forecasts,
        "daily_execution_test_metrics.csv": execution_metrics,
        "backtest_test_daily.csv": backtest_results,
        "backtest_test_summary.csv": backtest_summary,
        "backtest_test_weights.csv": weights,
        "final_backtest_comparison.csv": performance_comparison,
        "final_strategy_return_tests.csv": strategy_robustness,
        "final_fit_audit.csv": fit_audit
    }

    for filename, data in outputs.items():

        data.to_csv(
            PROCESSED_DIR / filename,
            index=False
        )

    # ========================================================
    # 14. Final diagnostics
    # ========================================================

    print("\nRegression Test Forecast Shape:")
    print(reg_predictions.shape)

    print("\nClassification Test Forecast Shape:")
    print(cls_predictions.shape)

    print("\nEvent Test Forecast Shape:")
    print(event_predictions.shape)

    print("\nExecutable Daily Test Forecast Shape:")
    print(daily_forecasts.shape)

    print("\nTest Backtest Dataset Shape:")
    print(backtest_results.shape)

    print("\nTraining and Execution Timing Violations:")
    print({
        "Daily": daily_violations,
        "Event": event_violations,
        "Execution": execution_violations
    })

    print("\nFrozen Regression Model Evaluation:")
    print(reg_comparison.round(4).to_string(index=False))

    print("\nFrozen Classification Model Evaluation:")
    print(cls_comparison.round(4).to_string(index=False))

    print("\nClassification Test Balanced Accuracy:")
    print(
        cls_metrics.pivot(
            index="Asset",
            columns="Model",
            values="Balanced_Accuracy_Pct"
        ).round(2).to_string()
    )

    print("\nForecast Loss Robustness Tests:")
    print(
        forecast_robustness.round(6)
        .to_string(index=False)
    )

    print("\nEvent Test Sample Sizes:")
    print(
        event_predictions.drop_duplicates(
            ["Report", "Signal_Date"]
        ).groupby("Report")["Signal_Date"].agg(
            Events="size",
            First_Event="min",
            Last_Event="max"
        )
    )

    print("\nEvent Test RMSE:")
    print(
        event_metrics.pivot(
            index=["Report", "Asset"],
            columns="Model",
            values="RMSE"
        ).round(4).to_string()
    )

    print("\nExecutable Daily Forecast Performance:")
    print(
        execution_metrics.round(4)
        .to_string(index=False)
    )

    print("\n2025 Cumulative Net Returns by Transaction Cost:")
    print(
        backtest_summary.pivot(
            index="Strategy",
            columns="Cost_BPS",
            values="Cumulative_Return_Pct"
        ).round(4).to_string()
    )

    print("\n2025 Strategy Performance — 10 BPS:")
    print(
        backtest_summary.loc[
            backtest_summary["Cost_BPS"] == PRIMARY_COST_BPS
        ].round(4).to_string(index=False)
    )

    print("\n2024 vs 2025 Strategy Performance — 10 BPS:")
    comparison_columns = [
        "Strategy",
        "Cumulative_Return_Pct_2024",
        "Cumulative_Return_Pct_2025",
        "Return_Change_PP"
    ]

    print(
        performance_comparison.loc[
            performance_comparison["Cost_BPS"]
            == PRIMARY_COST_BPS,
            comparison_columns
        ].round(4).to_string(index=False)
    )

    print("\nStrategy Return Differential Tests:")
    print(
        strategy_robustness.round(6)
        .to_string(index=False)
    )

    print("\n2025 Test Evaluation Successfully Completed.")

    print("\nNo test-based model reselection performed.")

    print(f"\nDatasets saved: {len(outputs)}")


if __name__ == "__main__":

    main()



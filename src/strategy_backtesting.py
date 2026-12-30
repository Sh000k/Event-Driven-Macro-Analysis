from pathlib import Path

import numpy as np
import pandas as pd

from daily_return_prediction import (
    MODEL_SPECS as REGRESSION_SPECS,
    build_model,
    FEATURE_SETS
)

from daily_direction_prediction import (
    MODEL_SPECS as CLASSIFIER_SPECS,
    build_classifier
)


# ============================================================
# 1. Configuration
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"

ASSETS = ["SPY", "QQQ", "TLT", "GLD", "USO", "UUP"]

COST_SCENARIOS = [0, 5, 10, 25]

TARGET = "Executable_Return_Pct"

EVENT_MODELS = {
    "Expanding_Event_Mean": "Event_Historical_Mean",
    "Ridge_Response_Only": "Event_Response_Only",
    "Ridge_Surprises_Only": "Event_Surprises_Only",
    "Ridge_Combined": "Event_Combined"
}


# ============================================================
# 2. Load market returns
# ============================================================

def load_market_returns():

    market = pd.read_csv(
        PROCESSED_DIR / "market_returns.csv",
        parse_dates=["Date"]
    )

    market = market.sort_values("Date")

    assert not market["Date"].duplicated().any()

    columns = [
        f"{asset}_Daily_Return"
        for asset in ASSETS
    ]

    market = market.set_index("Date")[columns]

    market.columns = ASSETS

    # Convert percentage returns to decimals.

    return market / 100


# ============================================================
# 3. Construct executable daily targets
# ============================================================

def construct_daily_execution_dataset(df):

    result = df.sort_values(
        ["Asset", "Date"]
    ).copy()

    result["Signal_Date"] = result[
        "Feature_As_Of_Date"
    ]

    result["Entry_Date"] = result["Date"]

    result["Exit_Date"] = (
        result.groupby("Asset")["Date"]
        .shift(-1)
    )

    result[TARGET] = (
        result.groupby("Asset")["Return_Pct"]
        .shift(-1)
    )

    result["Exit_Sample"] = (
        result.groupby("Asset")["Sample"]
        .shift(-1)
    )

    # Holding periods must remain within the same sample.

    result = result.loc[
        result["Sample"] == result["Exit_Sample"]
    ].copy()

    result = result.dropna(
        subset=["Exit_Date", TARGET]
    )

    assert (
        result["Signal_Date"]
        < result["Entry_Date"]
    ).all()

    assert (
        result["Entry_Date"]
        < result["Exit_Date"]
    ).all()

    return result.reset_index(drop=True)


# ============================================================
# 4. Generate executable daily forecasts
# ============================================================

def forecast_daily_execution(
    dataset,
    regression_selection,
    classifier_selection,
    evaluation_sample="Validation"
):

    regression_map = (
        regression_selection
        .set_index("Asset")["Selected_Model"]
        .to_dict()
    )

    classifier_map = (
        classifier_selection
        .set_index("Asset")["Selected_Model"]
        .to_dict()
    )

    records = []
    audits = []

    for asset, group in dataset.groupby("Asset"):

        print(f"Generating executable daily forecasts: {asset}")

        group = group.sort_values("Entry_Date")

        reg_name = regression_map[asset]
        cls_name = classifier_map[asset]

        evaluation = group.loc[
            group["Sample"] == evaluation_sample
        ].copy()

        evaluation["Forecast_Month"] = (
            evaluation["Entry_Date"]
            .dt.to_period("M")
        )

        for month, batch in evaluation.groupby(
            "Forecast_Month"
        ):

            first_signal = batch["Signal_Date"].min()

            # Training targets must be realised by the
            # first forecast's information date.

            training = group.loc[
                group["Exit_Date"] <= first_signal
            ].copy()

            assert len(training) >= 250

            assert (
                training["Exit_Date"].max()
                <= first_signal
            )

            reg_model = None
            cls_model = None

            # --------------------------------------------
            # Regression model
            # --------------------------------------------

            if reg_name in REGRESSION_SPECS:

                reg_spec = REGRESSION_SPECS[reg_name]

                reg_features = FEATURE_SETS[
                    reg_spec["Feature_Set"]
                ]

                reg_model = build_model(reg_spec)

                reg_model.fit(
                    training[reg_features],
                    training[TARGET]
                )

                reg_predictions = reg_model.predict(
                    batch[reg_features]
                )

                audits.append({
                    "Asset": asset,
                    "Model_Type": "Regression",
                    "Model": reg_name,
                    "Forecast_Month": str(month),
                    "Training_Observations": len(training),
                    "Last_Training_Exit": (
                        training["Exit_Date"].max()
                    ),
                    "First_Signal_Date": first_signal
                })

            # --------------------------------------------
            # Classification model
            # --------------------------------------------

            if cls_name in CLASSIFIER_SPECS:

                cls_spec = CLASSIFIER_SPECS[cls_name]

                cls_features = FEATURE_SETS[
                    cls_spec["Feature_Set"]
                ]

                y_train = (
                    training[TARGET] > 0
                ).astype(int)

                assert y_train.nunique() == 2

                cls_model = build_classifier(cls_spec)

                cls_model.fit(
                    training[cls_features],
                    y_train
                )

                positive_index = list(
                    cls_model.classes_
                ).index(1)

                cls_predictions = (
                    cls_model.predict_proba(
                        batch[cls_features]
                    )[:, positive_index]
                )

                audits.append({
                    "Asset": asset,
                    "Model_Type": "Classification",
                    "Model": cls_name,
                    "Forecast_Month": str(month),
                    "Training_Observations": len(training),
                    "Last_Training_Exit": (
                        training["Exit_Date"].max()
                    ),
                    "First_Signal_Date": first_signal
                })

            # --------------------------------------------
            # Construct forecasts and simple benchmarks
            # --------------------------------------------

            for i, (_, row) in enumerate(batch.iterrows()):

                # Update benchmark information daily.

                available = group.loc[
                    group["Exit_Date"] <= row["Signal_Date"]
                ]

                if reg_model is not None:

                    predicted_return = reg_predictions[i]

                elif reg_name == "Expanding_Historical_Mean":

                    predicted_return = (
                        available[TARGET].mean()
                    )

                elif reg_name == "Zero_Return":

                    predicted_return = 0.0

                elif reg_name == "Previous_Day_Return":

                    predicted_return = row["Prior_Return_1D"]

                else:

                    raise ValueError(
                        f"Unknown regression model: {reg_name}"
                    )

                if cls_model is not None:

                    probability_up = cls_predictions[i]

                elif cls_name == "Neutral_Probability_50":

                    probability_up = 0.5

                elif cls_name == "Expanding_Up_Probability":

                    probability_up = (
                        available[TARGET] > 0
                    ).mean()

                else:

                    raise ValueError(
                        f"Unknown classifier: {cls_name}"
                    )

                records.append({
                    "Asset": asset,
                    "Sample": evaluation_sample,
                    "Signal_Date": row["Signal_Date"],
                    "Entry_Date": row["Entry_Date"],
                    "Exit_Date": row["Exit_Date"],
                    TARGET: row[TARGET],
                    "Regression_Model": reg_name,
                    "Predicted_Return_Pct": predicted_return,
                    "Classification_Model": cls_name,
                    "Probability_Up": probability_up
                })

    forecasts = pd.DataFrame(records)

    assert np.isfinite(
        forecasts["Predicted_Return_Pct"]
    ).all()

    assert forecasts["Probability_Up"].between(
        0, 1
    ).all()

    assert not forecasts.duplicated(
        ["Asset", "Entry_Date"]
    ).any()

    return forecasts, pd.DataFrame(audits)


# ============================================================
# 5. Construct portfolio target weights
# ============================================================

def construct_portfolio_weights(
    daily_forecasts,
    event_forecasts,
    calendar
):

    strategy_names = [
        "Cash",
        "Equal_Weight_Long",
        "Daily_Regression",
        "Daily_Classification",
        "Event_Historical_Mean",
        "Event_Response_Only",
        "Event_Surprises_Only",
        "Event_Combined",
        "Event_Long_Benchmark"
    ]

    weights = {
        strategy: pd.DataFrame(
            0.0,
            index=calendar,
            columns=ASSETS
        )
        for strategy in strategy_names
    }

    # Equal-weight long benchmark.
    # Liquidate at the final closing price.

    weights["Equal_Weight_Long"].iloc[:-1] = (
        1 / len(ASSETS)
    )

    # --------------------------------------------
    # Daily forecasting strategies
    # --------------------------------------------

    for _, row in daily_forecasts.iterrows():

        asset = row["Asset"]

        entry = row["Entry_Date"]
        exit_date = row["Exit_Date"]

        assert row["Signal_Date"] < entry < exit_date

        assert entry in calendar
        assert exit_date in calendar

        holding_mask = (
            (calendar >= entry)
            & (calendar < exit_date)
        )

        regression_position = np.sign(
            row["Predicted_Return_Pct"]
        )

        classification_position = np.sign(
            row["Probability_Up"] - 0.5
        )

        weights["Daily_Regression"].loc[
            holding_mask, asset
        ] += regression_position / len(ASSETS)

        weights["Daily_Classification"].loc[
            holding_mask, asset
        ] += classification_position / len(ASSETS)

    # --------------------------------------------
    # Event-driven forecasting strategies
    # --------------------------------------------

    event_allocation = 1 / (2 * len(ASSETS))

    relevant_events = event_forecasts.loc[
        event_forecasts["Model"].isin(EVENT_MODELS)
    ]

    for _, row in relevant_events.iterrows():

        entry = row["Entry_Date"]

        exit_date = row["Target_End_Date"]

        assert row["Signal_Date"] < entry < exit_date

        assert entry in calendar
        assert exit_date in calendar

        holding_mask = (
            (calendar >= entry)
            & (calendar < exit_date)
        )

        strategy = EVENT_MODELS[row["Model"]]

        direction = np.sign(
            row["Predicted_Return_Pct"]
        )

        weights[strategy].loc[
            holding_mask, row["Asset"]
        ] += direction * event_allocation

    # Long benchmark with identical event windows
    # and report-specific capital allocations.

    event_benchmark = event_forecasts.loc[
        event_forecasts["Model"] == "Ridge_Combined"
    ]

    for _, row in event_benchmark.iterrows():

        holding_mask = (
            (calendar >= row["Entry_Date"])
            & (calendar < row["Target_End_Date"])
        )

        weights["Event_Long_Benchmark"].loc[
            holding_mask, row["Asset"]
        ] += event_allocation

    # Verify exposure constraints.

    for strategy, frame in weights.items():

        gross_exposure = frame.abs().sum(axis=1)

        assert (
            gross_exposure <= 1.00000001
        ).all(), f"Exposure violation: {strategy}"

        assert np.allclose(
            frame.iloc[-1].to_numpy(),
            0
        ), f"Final positions remain open: {strategy}"

    return weights


# ============================================================
# 6. Transaction cost calculation
# ============================================================

def calculate_transaction_cost(
    drifted_weights,
    target_weights,
    cost_rate
):

    # Costs are charged on actual traded notional.
    # Solve consistently for post-cost target weights.

    cost_fraction = 0.0

    for _ in range(30):

        turnover = np.abs(
            target_weights * (1 - cost_fraction)
            - drifted_weights
        ).sum()

        updated_cost = cost_rate * turnover

        if abs(updated_cost - cost_fraction) < 1e-12:

            cost_fraction = updated_cost
            break

        cost_fraction = updated_cost

    turnover = np.abs(
        target_weights * (1 - cost_fraction)
        - drifted_weights
    ).sum()

    return cost_fraction, turnover


# ============================================================
# 7. Portfolio backtesting engine
# ============================================================

def backtest_portfolio(
    market,
    target_weights,
    strategy,
    cost_bps
):

    cost_rate = cost_bps / 10000

    equity = 1.0

    previous_weights = np.zeros(len(ASSETS))

    records = []

    for date in target_weights.index:

        returns = market.loc[
            date, ASSETS
        ].to_numpy(dtype=float)

        target = target_weights.loc[
            date, ASSETS
        ].to_numpy(dtype=float)

        # Today's close-to-close return is earned on
        # positions established at the previous close.

        gross_return = np.dot(
            previous_weights,
            returns
        )

        assert 1 + gross_return > 0

        equity_before_cost = (
            equity * (1 + gross_return)
        )

        # Market movements cause existing portfolio
        # weights to drift before rebalancing.

        drifted_weights = (
            previous_weights
            * (1 + returns)
            / (1 + gross_return)
        )

        cost_fraction, turnover = (
            calculate_transaction_cost(
                drifted_weights,
                target,
                cost_rate
            )
        )

        transaction_cost = (
            equity_before_cost * cost_fraction
        )

        equity_after_cost = (
            equity_before_cost - transaction_cost
        )

        net_return = (
            equity_after_cost / equity - 1
        )

        records.append({
            "Date": date,
            "Strategy": strategy,
            "Cost_BPS": cost_bps,
            "Gross_Return_Pct": gross_return * 100,
            "Net_Return_Pct": net_return * 100,
            "Equity": equity_after_cost,
            "Turnover_Pct": turnover * 100,
            "Transaction_Cost": transaction_cost,
            "Gross_Exposure_Pct": (
                np.abs(previous_weights).sum() * 100
            ),
            "Net_Exposure_Pct": (
                previous_weights.sum() * 100
            )
        })

        equity = equity_after_cost

        previous_weights = target.copy()

    result = pd.DataFrame(records)

    # Include initial portfolio equity in the peak.

    result["Running_Peak"] = (
        result["Equity"]
        .cummax()
        .clip(lower=1.0)
    )

    result["Drawdown_Pct"] = (
        result["Equity"]
        / result["Running_Peak"]
        - 1
    ) * 100

    return result


# ============================================================
# 8. Performance evaluation
# ============================================================

def evaluate_backtests(results):

    records = []

    for (strategy, cost), group in results.groupby(
        ["Strategy", "Cost_BPS"]
    ):

        group = group.sort_values("Date")

        returns = group["Net_Return_Pct"] / 100

        volatility = returns.std(ddof=1)

        annualised_return = returns.mean() * 252

        annualised_volatility = (
            volatility * np.sqrt(252)
        )

        ratio = (
            annualised_return / annualised_volatility
            if annualised_volatility > 0
            else np.nan
        )

        records.append({
            "Strategy": strategy,
            "Cost_BPS": cost,
            "Trading_Days": len(group),
            "Cumulative_Return_Pct": (
                group["Equity"].iloc[-1] - 1
            ) * 100,
            "Annualised_Volatility_Pct": (
                annualised_volatility * 100
            ),
            "Return_Volatility_Ratio": ratio,
            "Maximum_Drawdown_Pct": (
                group["Drawdown_Pct"].min()
            ),
            "Average_Gross_Exposure_Pct": (
                group["Gross_Exposure_Pct"].mean()
            ),
            "Average_Net_Exposure_Pct": (
                group["Net_Exposure_Pct"].mean()
            ),
            "Total_Turnover_Pct": (
                group["Turnover_Pct"].sum()
            ),
            "Total_Cost_Pct_Initial_Capital": (
                group["Transaction_Cost"].sum() * 100
            )
        })

    return pd.DataFrame(records)


# ============================================================
# 9. Complete backtesting function
# ============================================================

def run_backtests(
    daily_forecasts,
    event_forecasts,
    market,
    year
):

    market_sample = market.loc[
        market.index.year == year
    ].copy()

    assert np.isfinite(
        market_sample.to_numpy()
    ).all()

    # Verify daily forecast targets against actual
    # close-to-close market returns.

    for _, row in daily_forecasts.iterrows():

        realised = market.loc[
            row["Exit_Date"],
            row["Asset"]
        ] * 100

        assert np.isclose(
            realised,
            row[TARGET],
            atol=1e-8
        )

    # Verify event targets against compounded returns.

    for _, row in event_forecasts.iterrows():

        holding = market.loc[
            (
                market.index > row["Entry_Date"]
            )
            & (
                market.index <= row["Target_End_Date"]
            ),
            row["Asset"]
        ]

        assert len(holding) == 2

        realised = (
            np.prod(1 + holding.to_numpy()) - 1
        ) * 100

        assert np.isclose(
            realised,
            row["Target_Return_Pct"],
            atol=1e-8
        )

    weights = construct_portfolio_weights(
        daily_forecasts,
        event_forecasts,
        market_sample.index
    )

    all_results = []
    all_weights = []

    for strategy, frame in weights.items():

        print(f"Backtesting {strategy}...")

        saved_weights = frame.copy()

        saved_weights["Strategy"] = strategy

        saved_weights.index.name = "Date"

        all_weights.append(
            saved_weights.reset_index()
        )

        for cost in COST_SCENARIOS:

            result = backtest_portfolio(
                market_sample,
                frame,
                strategy,
                cost
            )

            all_results.append(result)

    results = pd.concat(
        all_results,
        ignore_index=True
    )

    weight_results = pd.concat(
        all_weights,
        ignore_index=True
    )

    summary = evaluate_backtests(results)

    return results, summary, weight_results


# ============================================================
# 10. Main validation-period analysis
# ============================================================

def main():

    market = load_market_returns()

    daily_data = pd.read_csv(
        PROCESSED_DIR / "daily_prediction_dataset.csv",
        parse_dates=[
            "Date",
            "Feature_As_Of_Date"
        ]
    )

    # Continue to reserve 2025 for final evaluation.

    daily_data = daily_data.loc[
        daily_data["Sample"].isin(
            ["Training", "Validation"]
        )
    ].copy()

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

    execution_dataset = (
        construct_daily_execution_dataset(daily_data)
    )

    daily_forecasts, audit = forecast_daily_execution(
        execution_dataset,
        regression_selection,
        classifier_selection
    )

    event_forecasts = pd.read_csv(
        PROCESSED_DIR / "event_validation_predictions.csv",
        parse_dates=[
            "Signal_Date",
            "Entry_Date",
            "Target_End_Date"
        ]
    )

    assert (
        event_forecasts["Sample"] == "Validation"
    ).all()

    assert (
        daily_forecasts["Sample"] == "Validation"
    ).all()

    results, summary, weights = run_backtests(
        daily_forecasts,
        event_forecasts,
        market,
        year=2024
    )

    # ========================================================
    # 11. Save results
    # ========================================================

    execution_dataset.to_csv(
        PROCESSED_DIR / "daily_execution_dataset.csv",
        index=False
    )

    daily_forecasts.to_csv(
        PROCESSED_DIR / "daily_execution_validation_forecasts.csv",
        index=False
    )

    audit.to_csv(
        PROCESSED_DIR / "backtest_daily_fit_audit.csv",
        index=False
    )

    results.to_csv(
        PROCESSED_DIR / "backtest_validation_daily.csv",
        index=False
    )

    summary.to_csv(
        PROCESSED_DIR / "backtest_validation_summary.csv",
        index=False
    )

    weights.to_csv(
        PROCESSED_DIR / "backtest_validation_weights.csv",
        index=False
    )

    # ========================================================
    # 12. Diagnostics
    # ========================================================

    print("\nDaily Execution Dataset Shape:")
    print(execution_dataset.shape)

    print("\nExecutable Daily Forecasts by Asset:")
    print(
        daily_forecasts.groupby("Asset").size()
    )

    print("\nDaily Model Fit Count:")
    print(len(audit))

    print("\nTraining Target Leakage Violations:")
    print(
        (
            audit["Last_Training_Exit"]
            > audit["First_Signal_Date"]
        ).sum()
    )

    print("\nExecution Alignment Violations:")
    print(
        (
            daily_forecasts["Signal_Date"]
            >= daily_forecasts["Entry_Date"]
        ).sum()
        +
        (
            daily_forecasts["Entry_Date"]
            >= daily_forecasts["Exit_Date"]
        ).sum()
    )

    print("\nNumber of Strategies:")
    print(results["Strategy"].nunique())

    print("\nBacktest Dataset Shape:")
    print(results.shape)

    print("\nMaximum Target Gross Exposure (%):")
    print(
        weights.groupby("Strategy")[ASSETS]
        .apply(
            lambda x: x.abs().sum(axis=1).max() * 100
        )
        .round(4)
    )

    print("\nCumulative Net Returns by Cost Scenario:")
    print(
        summary.pivot(
            index="Strategy",
            columns="Cost_BPS",
            values="Cumulative_Return_Pct"
        ).round(4).to_string()
    )

    print("\nStrategy Performance — 10 BPS Costs:")
    print(
        summary.loc[
            summary["Cost_BPS"] == 10
        ].round(4).to_string(index=False)
    )

    print("\nMaximum Drawdown by Cost Scenario:")
    print(
        summary.pivot(
            index="Strategy",
            columns="Cost_BPS",
            values="Maximum_Drawdown_Pct"
        ).round(4).to_string()
    )

    print("\nAnnualised Return-to-Volatility Ratios:")
    print(
        summary.pivot(
            index="Strategy",
            columns="Cost_BPS",
            values="Return_Volatility_Ratio"
        ).round(4).to_string()
    )

    print("\n2025 test-period backtests evaluated: 0")

    print("\nStrategy backtesting successfully completed.")


if __name__ == "__main__":

    main()
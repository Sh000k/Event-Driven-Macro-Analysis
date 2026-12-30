from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm

from statsmodels.stats.multitest import multipletests


# --------------------------------------------------
# 1. Configuration
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parents[1]
PROCESSED_DIR = BASE_DIR / "data" / "processed"

ASSETS = ["SPY", "QQQ", "TLT", "GLD", "USO", "UUP"]

INDICATORS = ["Headline CPI", "Monetary Policy"]

MIN_STATE_OBSERVATIONS = 10


# --------------------------------------------------
# 2. Load existing datasets
# --------------------------------------------------

events = pd.read_csv(
    PROCESSED_DIR / "unified_economic_event_returns.csv",
    parse_dates=["Release_Date", "Event_Trading_Date"]
)

macro = pd.read_csv(
    PROCESSED_DIR / "macro_regimes.csv",
    parse_dates=["Date"]
).sort_values("Date").reset_index(drop=True)

assert macro["Date"].is_unique


# --------------------------------------------------
# 3. Construct previous-day economic context
# --------------------------------------------------

CONTEXT_COLUMNS = [
    "Macro_Regime",
    "CPI_YoY_Pct",
    "GDP_Nominal_YoY_Pct",
    "GDP_Momentum_PP",
    "Inflation_Momentum_PP",
    "Federal_Funds_Rate",
    "VIX"
]

context = macro[["Date"]].copy()

context["Context_Date"] = macro["Date"].shift(1)

for column in CONTEXT_COLUMNS:

    context[f"Prior_{column}"] = macro[column].shift(1)

context = context.rename(
    columns={"Date": "Event_Trading_Date"}
)

merged = events.merge(
    context,
    on="Event_Trading_Date",
    how="left",
    validate="many_to_one",
    indicator=True
)

print("\nEconomic Context Merge Validation:")
print(merged["_merge"].value_counts())

assert (merged["_merge"] == "both").all()

assert (
    merged["Context_Date"].isna()
    |
    (
        merged["Context_Date"]
        < merged["Event_Trading_Date"]
    )
).all()

merged = merged.drop(columns="_merge")


# --------------------------------------------------
# 4. Select primary research sample
# --------------------------------------------------

primary = merged[
    (merged["Trading_Day_Release"])
    & (merged["Other_Events_Same_Day"] == 0)
].copy()

primary["Prior_Macro_Regime"] = (
    primary["Prior_Macro_Regime"]
    .fillna("Unavailable")
)

event_level = primary.drop_duplicates(
    subset=["Event_ID", "Indicator"]
)

print("\nPrevious-Day Macro Regime Distribution:")

print(
    pd.crosstab(
        event_level["Indicator"],
        event_level["Prior_Macro_Regime"]
    ).to_string()
)

print("\nEconomic Context Availability:")

print(
    event_level.groupby("Indicator").agg(
        Total_Events=("Event_ID", "nunique"),
        Available_CPI=("Prior_CPI_YoY_Pct", "count"),
        Available_VIX=("Prior_VIX", "count")
    )
)


# --------------------------------------------------
# 5. Descriptive original-regime sensitivities
# --------------------------------------------------

regime_records = []

for keys, group in primary.groupby(
    ["Indicator", "Asset", "Prior_Macro_Regime"]
):

    indicator, asset, regime = keys

    if regime in ["Insufficient Data", "Unavailable"]:
        continue

    x = group["Scaled_Surprise"].to_numpy()
    y = group["Event_Day_Return"].to_numpy()

    coefficient = np.nan

    # Descriptive estimates only when at least
    # eight valid observations are available

    if len(x) >= 8 and np.ptp(x) > 1e-12:

        centred_x = x - x.mean()

        coefficient = (
            np.sum(centred_x * (y - y.mean()))
            / np.sum(centred_x ** 2)
        )

    regime_records.append({
        "Indicator": indicator,
        "Asset": asset,
        "Macro_Regime": regime,
        "Events": len(group),
        "Mean_Event_Day_Return": y.mean(),
        "Surprise_Sensitivity": coefficient
    })

regime_summary = pd.DataFrame(regime_records)


# --------------------------------------------------
# 6. Define baseline and alternative economic states
# --------------------------------------------------

STATE_DEFINITIONS = [
    {
        "State": "Inflation",
        "Variable": "Prior_CPI_YoY_Pct",
        "Threshold": 3.0,
        "Specification": "Baseline"
    },

    {
        "State": "Market Stress",
        "Variable": "Prior_VIX",
        "Threshold": 20.0,
        "Specification": "Baseline"
    },

    {
        "State": "Inflation",
        "Variable": "Prior_CPI_YoY_Pct",
        "Threshold": 2.5,
        "Specification": "Sensitivity"
    },

    {
        "State": "Inflation",
        "Variable": "Prior_CPI_YoY_Pct",
        "Threshold": 4.0,
        "Specification": "Sensitivity"
    },

    {
        "State": "Market Stress",
        "Variable": "Prior_VIX",
        "Threshold": 15.0,
        "Specification": "Sensitivity"
    },

    {
        "State": "Market Stress",
        "Variable": "Prior_VIX",
        "Threshold": 25.0,
        "Specification": "Sensitivity"
    }
]


# --------------------------------------------------
# 7. Estimate interaction regressions
# --------------------------------------------------

regression_records = []

for definition in STATE_DEFINITIONS:

    variable = definition["Variable"]
    threshold = definition["Threshold"]

    for indicator in INDICATORS:

        for asset in ASSETS:

            group = primary[
                (primary["Indicator"] == indicator)
                & (primary["Asset"] == asset)
            ].dropna(subset=[
                variable,
                "Scaled_Surprise",
                "Event_Day_Return"
            ]).copy()

            group["High_State"] = (
                group[variable] >= threshold
            ).astype(int)

            low_state = group[group["High_State"] == 0]
            high_state = group[group["High_State"] == 1]

            n_low = len(low_state)
            n_high = len(high_state)

            result = {
                "Indicator": indicator,
                "Asset": asset,
                "State": definition["State"],
                "Threshold": threshold,
                "Specification": definition["Specification"],
                "Observations": len(group),
                "Low_State_Events": n_low,
                "High_State_Events": n_high,
                "Interaction_P_Value": np.nan
            }

            if min(n_low, n_high) < MIN_STATE_OBSERVATIONS:

                result["Model_Status"] = (
                    "Insufficient state observations"
                )

                regression_records.append(result)

                continue

            group["Interaction"] = (
                group["Scaled_Surprise"]
                * group["High_State"]
            )

            X = sm.add_constant(
                group[[
                    "Scaled_Surprise",
                    "High_State",
                    "Interaction"
                ]],
                has_constant="add"
            )

            y = group["Event_Day_Return"]

            if np.linalg.matrix_rank(X) < X.shape[1]:

                result["Model_Status"] = (
                    "Insufficient predictor variation"
                )

                regression_records.append(result)

                continue

            model = sm.OLS(y, X).fit(
                cov_type="HC3",
                use_t=True
            )

            confidence = model.conf_int()

            low_coefficient = model.params["Scaled_Surprise"]

            interaction_coefficient = model.params["Interaction"]

            high_coefficient = (
                low_coefficient + interaction_coefficient
            )

            result.update({
                "Model_Status": "Estimated",

                "Low_State_Coefficient": low_coefficient,

                "High_State_Coefficient": high_coefficient,

                "Interaction_Coefficient": (
                    interaction_coefficient
                ),

                "Interaction_P_Value": (
                    model.pvalues["Interaction"]
                ),

                "Interaction_CI_Lower": (
                    confidence.loc["Interaction", 0]
                ),

                "Interaction_CI_Upper": (
                    confidence.loc["Interaction", 1]
                ),

                "R_Squared": model.rsquared,

                "Adjusted_R_Squared": model.rsquared_adj
            })

            regression_records.append(result)

results = pd.DataFrame(regression_records)


# --------------------------------------------------
# 8. Adjust baseline interaction p-values
# --------------------------------------------------

baseline = results["Specification"] == "Baseline"

primary_tests = results.loc[baseline].copy()

# Two indicators x six assets x two states

assert len(primary_tests) == 24

valid_p = primary_tests["Interaction_P_Value"]

p_values = valid_p.fillna(1)

adjusted = multipletests(
    p_values,
    method="holm"
)[1]

results["Holm_Adjusted_P"] = np.nan

results.loc[
    primary_tests.index, "Holm_Adjusted_P"
] = np.where(
    valid_p.notna(),
    adjusted,
    np.nan
)


# --------------------------------------------------
# 9. Display regime-dependent sensitivities
# --------------------------------------------------

baseline_results = results[
    results["Specification"] == "Baseline"
]

print("\nBaseline Model Estimation Status:")
print(baseline_results["Model_Status"].value_counts())

print("\nRegime-Dependent Market Sensitivities:")

print(
    baseline_results[[
        "Indicator",
        "Asset",
        "State",
        "Low_State_Events",
        "High_State_Events",
        "Low_State_Coefficient",
        "High_State_Coefficient",
        "Interaction_Coefficient",
        "Interaction_P_Value",
        "Holm_Adjusted_P",
        "R_Squared"
    ]].round(4).to_string(index=False)
)

print("\nSignificant Baseline Interactions:")

print(
    baseline_results[
        baseline_results["Holm_Adjusted_P"] < 0.05
    ].round(4).to_string(index=False)
)

print("\nAlternative Threshold Sensitivity — GLD and UUP:")

print(
    results[
        results["Asset"].isin(["GLD", "UUP"])
    ][[
        "Indicator",
        "Asset",
        "State",
        "Threshold",
        "Low_State_Events",
        "High_State_Events",
        "Low_State_Coefficient",
        "High_State_Coefficient",
        "Interaction_Coefficient",
        "Interaction_P_Value"
    ]].round(4).to_string(index=False)
)


# --------------------------------------------------
# 10. Follow-up labour market leverage diagnostics
# --------------------------------------------------

influence = pd.read_csv(
    PROCESSED_DIR / "labour_market_influence_diagnostics.csv"
)

highest_leverage = influence.sort_values(
    "Leverage",
    ascending=False
).groupby(
    ["Asset", "Predictor", "Horizon"]
).head(2)

print("\nHighest Leverage Labour Market Events:")

print(
    highest_leverage[[
        "Asset",
        "Predictor",
        "Release_Date",
        "Scaled_Surprise",
        "Leverage",
        "Cooks_Distance",
        "Coefficient_Without_Event"
    ]].round(4).to_string(index=False)
)


# --------------------------------------------------
# 11. Save datasets
# --------------------------------------------------

merged.to_csv(
    PROCESSED_DIR / "regime_conditioned_event_returns.csv",
    index=False
)

regime_summary.to_csv(
    PROCESSED_DIR / "macro_regime_event_sensitivities.csv",
    index=False
)

results.to_csv(
    PROCESSED_DIR / "regime_interaction_regressions.csv",
    index=False
)

print("\nRegime-dependent event models successfully saved.")


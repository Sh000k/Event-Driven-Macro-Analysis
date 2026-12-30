import pandas as pd
import numpy as np
import statsmodels.api as sm
from pathlib import Path


# ==========================================
# 1. Load existing CPI event data
# ==========================================

processed_dir = Path("data/processed")

df = pd.read_csv(
    processed_dir / "cpi_surprise_event_returns.csv"
)

df["Release_Date"] = pd.to_datetime(
    df["Release_Date"]
)

df = df.sort_values("Release_Date")


# ==========================================
# 2. Select valid surprise observations
# ==========================================

df = df.dropna(
    subset=[
        "Headline_Surprise_PP",
        "Core_Surprise_PP"
    ]
).copy()

if df.duplicated(
    subset=["Event_ID", "Asset"]
).any():

    raise ValueError(
        "Duplicate asset-event records detected."
    )


# ==========================================
# 3. Scale economic surprises
# ==========================================

df["Headline_Scaled"] = (
    df["Headline_Surprise_PP"] / 0.1
)

df["Core_Scaled"] = (
    df["Core_Surprise_PP"] / 0.1
)


# ==========================================
# 4. Define research samples
# ==========================================

trading_day_sample = df[
    df["Non_Trading_Day_Release"] == False
].copy()

reduced_sample = trading_day_sample[
    trading_day_sample["Other_Events_In_Window"] == 0
].copy()

samples = {
    "Trading-Day Releases": trading_day_sample,
    "Reduced Overlap": reduced_sample
}


# ==========================================
# 5. Define regression specifications
# ==========================================

models = {
    "Headline Only": [
        "Headline_Scaled"
    ],

    "Core Only": [
        "Core_Scaled"
    ],

    "Joint Model": [
        "Headline_Scaled",
        "Core_Scaled"
    ]
}

outcomes = {
    "Event Day": "Event_Day_Return",

    "Event to T+3": "Event_To_Plus3_Return"
}


# ==========================================
# 6. Measure surprise correlation
# ==========================================

correlation_results = []

for sample_name, sample_df in samples.items():

    unique_events = sample_df[[
        "Event_ID",
        "Headline_Surprise_PP",
        "Core_Surprise_PP"
    ]].drop_duplicates()

    correlation = unique_events[
        "Headline_Surprise_PP"
    ].corr(
        unique_events["Core_Surprise_PP"]
    )

    vif = (
        1 / (1 - correlation ** 2)
        if abs(correlation) < 1
        else np.inf
    )

    correlation_results.append({
        "Sample": sample_name,

        "Events": len(unique_events),

        "Headline_Core_Correlation": correlation,

        "VIF": vif
    })

correlation_summary = pd.DataFrame(
    correlation_results
)


# ==========================================
# 7. Create regression function
# ==========================================

def estimate_sensitivity(
    df,
    predictors,
    outcome,
    sample_name,
    model_name,
    horizon
):

    model_df = df.dropna(
        subset=predictors + [outcome]
    ).copy()

    X = model_df[predictors]

    X = sm.add_constant(
        X,
        has_constant="add"
    )

    y = model_df[outcome]

    # Check sufficient observations
    if len(y) <= X.shape[1]:

        return []

    # Check for perfect multicollinearity
    if np.linalg.matrix_rank(
        X.to_numpy()
    ) < X.shape[1]:

        return []

    # Estimate ordinary least squares
    model = sm.OLS(y, X).fit(
        cov_type="HC3"
    )

    confidence_intervals = model.conf_int()

    results = []

    for predictor in predictors:

        indicator = predictor.replace(
            "_Scaled", ""
        )

        results.append({

            "Sample": sample_name,

            "Asset": model_df["Asset"].iloc[0],

            "Horizon": horizon,

            "Model": model_name,

            "Indicator": indicator,

            "Observations": int(model.nobs),

            "Intercept": model.params["const"],

            "Sensitivity_Per_0_1PP":
                model.params[predictor],

            "HC3_Standard_Error":
                model.bse[predictor],

            "HC3_CI_Lower":
                confidence_intervals.loc[predictor, 0],

            "HC3_CI_Upper":
                confidence_intervals.loc[predictor, 1],

            "R_Squared": model.rsquared,

            "Adjusted_R_Squared":
                model.rsquared_adj
        })

    return results


# ==========================================
# 8. Run every regression
# ==========================================

all_results = []

for sample_name, sample_df in samples.items():

    for asset, asset_df in sample_df.groupby("Asset"):

        for horizon, outcome in outcomes.items():

            for model_name, predictors in models.items():

                results = estimate_sensitivity(
                    asset_df,
                    predictors,
                    outcome,
                    sample_name,
                    model_name,
                    horizon
                )

                all_results.extend(results)

regression_results = pd.DataFrame(
    all_results
)


# ==========================================
# 9. Display multicollinearity diagnostics
# ==========================================

print("\nHeadline and Core CPI Correlation:")

print(
    correlation_summary.round(3)
    .to_string(index=False)
)


# ==========================================
# 10. Display estimated asset sensitivities
# ==========================================

for sample_name in samples:

    for horizon in outcomes:

        selected = regression_results[
            (regression_results["Sample"]
             == sample_name)
            & (regression_results["Horizon"]
               == horizon)
        ].copy()

        selected["Estimate"] = (
            selected["Model"]
            + " - "
            + selected["Indicator"]
        )

        sensitivity_table = selected.pivot(
            index="Asset",
            columns="Estimate",
            values="Sensitivity_Per_0_1PP"
        )

        print(f"\n{sample_name} — {horizon}:")

        print(
            sensitivity_table.round(3)
            .to_string()
        )


# ==========================================
# 11. Display model explanatory power
# ==========================================

joint_models = regression_results[
    (regression_results["Model"] == "Joint Model")
    & (regression_results["Indicator"] == "Headline")
]

print("\nJoint Model Explanatory Power:")

print(
    joint_models[[
        "Sample",
        "Asset",
        "Horizon",
        "Observations",
        "R_Squared",
        "Adjusted_R_Squared"
    ]]
    .round(3)
    .to_string(index=False)
)


# ==========================================
# 12. Save research outputs
# ==========================================

regression_results.to_csv(
    processed_dir / "cpi_surprise_sensitivities.csv",
    index=False
)

correlation_summary.to_csv(
    processed_dir / "cpi_surprise_correlation.csv",
    index=False
)

print("\nCPI sensitivity analysis successfully saved.")


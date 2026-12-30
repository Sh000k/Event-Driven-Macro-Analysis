from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm

from statsmodels.stats.outliers_influence import (
    variance_inflation_factor
)

from statsmodels.stats.multitest import multipletests


# --------------------------------------------------
# 1. Configuration
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parents[1]

PROCESSED_DIR = BASE_DIR / "data" / "processed"

panel = pd.read_csv(
    PROCESSED_DIR / "unified_economic_event_returns.csv",
    parse_dates=["Release_Date", "Event_Trading_Date"]
)

REPORTS = {
    "Inflation": {
        "Event_Type": "CPI",
        "Predictors": ["Headline CPI", "Core CPI"]
    },

    "Labour Market": {
        "Event_Type": "UNRATE",
        "Predictors": ["NFP", "Unemployment", "AHE"]
    }
}

HORIZONS = {
    "Event Day": "Event_Day_Return",
    "Event to T+3": "Event_To_Plus3_Return"
}

regression_records = []
vif_records = []
influence_records = []
sample_records = []


# --------------------------------------------------
# 2. Construct multivariate datasets
# --------------------------------------------------

def prepare_report(event_type, predictors):

    data = panel[
        (panel["Event_Type"] == event_type)
        & (panel["Trading_Day_Release"])
    ].copy()

    assert not data.duplicated(
        subset=["Event_ID", "Asset", "Indicator"]
    ).any()

    metadata = data[[
        "Event_ID",
        "Asset",
        "Release_Date",
        "Other_Events_Same_Day",
        "Other_Events_Plus_Minus3",
        "Event_Day_Return",
        "Event_To_Plus3_Return"
    ]].drop_duplicates()

    assert not metadata.duplicated(
        subset=["Event_ID", "Asset"]
    ).any()

    surprises = data.pivot(
        index=["Event_ID", "Asset"],
        columns="Indicator",
        values="Scaled_Surprise"
    ).reset_index()

    merged = metadata.merge(
        surprises,
        on=["Event_ID", "Asset"],
        validate="one_to_one"
    )

    # All models use the same complete observations

    merged = merged.dropna(
        subset=predictors
    ).copy()

    return merged


# --------------------------------------------------
# 3. Construct model samples
# --------------------------------------------------

for report_name, configuration in REPORTS.items():

    predictors = configuration["Predictors"]

    data = prepare_report(
        configuration["Event_Type"],
        predictors
    )

    primary = data[
        data["Other_Events_Same_Day"] == 0
    ].copy()

    post_2020 = primary[
        primary["Release_Date"] >= "2021-01-01"
    ].copy()

    reduced = primary[
        primary["Other_Events_Plus_Minus3"] == 0
    ].copy()

    samples = {
        "Primary": primary,
        "Post-2020": post_2020,
        "Reduced Overlap": reduced
    }

    model_specifications = {
        f"Single - {predictor}": [predictor]
        for predictor in predictors
    }

    model_specifications["Joint Model"] = predictors


    # --------------------------------------------------
    # 4. Multicollinearity diagnostics
    # --------------------------------------------------

    for sample_name, sample in samples.items():

        event_level = sample.drop_duplicates(
            subset="Event_ID"
        )

        sample_records.append({
            "Report": report_name,
            "Sample": sample_name,
            "Events": len(event_level)
        })

        if len(event_level) > len(predictors) + 1:

            X_vif = sm.add_constant(
                event_level[predictors],
                has_constant="add"
            )

            for index, predictor in enumerate(
                predictors, start=1
            ):

                vif_records.append({
                    "Report": report_name,
                    "Sample": sample_name,
                    "Predictor": predictor,
                    "VIF": variance_inflation_factor(
                        X_vif.to_numpy(), index
                    )
                })


        # --------------------------------------------------
        # 5. Estimate individual and joint models
        # --------------------------------------------------

        for asset, group in sample.groupby("Asset"):

            group = group.sort_values(
                "Release_Date"
            ).reset_index(drop=True)

            for horizon, return_column in HORIZONS.items():

                for model_name, variables in (
                    model_specifications.items()
                ):

                    model_data = group.dropna(
                        subset=variables + [return_column]
                    ).copy()

                    # Minimum sample screening

                    if len(model_data) < max(
                        12, len(variables) + 8
                    ):
                        continue

                    X = sm.add_constant(
                        model_data[variables],
                        has_constant="add"
                    )

                    y = model_data[return_column]

                    if np.linalg.matrix_rank(X) < X.shape[1]:
                        continue

                    model = sm.OLS(y, X).fit(
                        cov_type="HC3",
                        use_t=True
                    )

                    confidence = model.conf_int()

                    for predictor in variables:

                        regression_records.append({
                            "Report": report_name,
                            "Sample": sample_name,
                            "Asset": asset,
                            "Horizon": horizon,
                            "Model": model_name,
                            "Predictor": predictor,
                            "Observations": int(model.nobs),

                            "Coefficient": (
                                model.params[predictor]
                            ),

                            "Robust_SE": model.bse[predictor],

                            "P_Value": model.pvalues[predictor],

                            "CI_Lower_95": (
                                confidence.loc[predictor, 0]
                            ),

                            "CI_Upper_95": (
                                confidence.loc[predictor, 1]
                            ),

                            "R_Squared": model.rsquared,

                            "Adjusted_R_Squared": (
                                model.rsquared_adj
                            )
                        })


                    # --------------------------------------------------
                    # 6. Targeted labour-market influence diagnostics
                    # --------------------------------------------------

                    unemployment_check = (
                        model_name == "Single - Unemployment"
                        and asset in ["SPY", "GLD"]
                        and horizon == "Event Day"
                    )

                    nfp_check = (
                        model_name == "Single - NFP"
                        and asset == "QQQ"
                        and horizon == "Event to T+3"
                    )

                    if (
                        sample_name == "Primary"
                        and (unemployment_check or nfp_check)
                    ):

                        influence = model.get_influence()

                        full_coefficient = model.params.iloc[1]

                        X_array = X.to_numpy()
                        y_array = y.to_numpy()

                        for i in range(len(model_data)):

                            keep = np.arange(
                                len(model_data)
                            ) != i

                            loo_params = np.linalg.lstsq(
                                X_array[keep],
                                y_array[keep],
                                rcond=None
                            )[0]

                            coefficient_without_event = (
                                loo_params[1]
                            )

                            influence_records.append({
                                "Asset": asset,
                                "Horizon": horizon,
                                "Predictor": variables[0],

                                "Release_Date": model_data[
                                    "Release_Date"
                                ].iloc[i],

                                "Scaled_Surprise": model_data[
                                    variables[0]
                                ].iloc[i],

                                "Leverage": (
                                    influence.hat_matrix_diag[i]
                                ),

                                "Cooks_Distance": (
                                    influence.cooks_distance[0][i]
                                ),

                                "Full_Coefficient": (
                                    full_coefficient
                                ),

                                "Coefficient_Without_Event": (
                                    coefficient_without_event
                                ),

                                "Absolute_Coefficient_Change": abs(
                                    coefficient_without_event
                                    - full_coefficient
                                )
                            })


# --------------------------------------------------
# 7. Create results datasets
# --------------------------------------------------

results = pd.DataFrame(regression_records)

vif_results = pd.DataFrame(vif_records)

influence_results = pd.DataFrame(influence_records)

sample_sizes = pd.DataFrame(sample_records)


# --------------------------------------------------
# 8. Multiple testing for primary joint coefficients
# --------------------------------------------------

joint_mask = (
    (results["Sample"] == "Primary")
    & (results["Model"] == "Joint Model")
)

primary_joint = results.loc[joint_mask].copy()

# Five predictors x six assets x two horizons

planned_tests = 5 * 6 * 2

assert len(primary_joint) <= planned_tests

valid_p = primary_joint["P_Value"]

p_values = np.concatenate([
    valid_p.fillna(1).to_numpy(),
    np.ones(planned_tests - len(primary_joint))
])

adjusted = multipletests(
    p_values,
    method="holm"
)[1][:len(primary_joint)]

results["Holm_Adjusted_P"] = np.nan

results.loc[
    primary_joint.index, "Holm_Adjusted_P"
] = np.where(
    valid_p.notna(),
    adjusted,
    np.nan
)


# --------------------------------------------------
# 9. Diagnostics
# --------------------------------------------------

print("\nJoint Model Sample Sizes:")

print(
    sample_sizes.pivot(
        index="Report",
        columns="Sample",
        values="Events"
    )
)

print("\nVariance Inflation Factors:")

print(
    vif_results.pivot(
        index=["Report", "Predictor"],
        columns="Sample",
        values="VIF"
    ).round(3)
)


for report in REPORTS:

    print(f"\n{report} — Primary Joint Model:")

    print(
        results[
            (results["Report"] == report)
            & (results["Sample"] == "Primary")
            & (results["Model"] == "Joint Model")
            & (results["Horizon"] == "Event Day")
        ][[
            "Asset",
            "Predictor",
            "Observations",
            "Coefficient",
            "P_Value",
            "Holm_Adjusted_P",
            "R_Squared"
        ]].round(4).to_string(index=False)
    )


print("\nLabour Market — Pandemic Sensitivity Comparison:")

targeted = results[
    (
        (results["Predictor"] == "Unemployment")
        & results["Asset"].isin(["SPY", "GLD"])
        & (results["Horizon"] == "Event Day")
    )
    |
    (
        (results["Predictor"] == "NFP")
        & (results["Asset"] == "QQQ")
        & (results["Horizon"] == "Event to T+3")
    )
]

print(
    targeted[[
        "Sample",
        "Asset",
        "Predictor",
        "Horizon",
        "Model",
        "Observations",
        "Coefficient",
        "P_Value",
        "R_Squared"
    ]].round(4).to_string(index=False)
)


print("\nMost Influential Labour Market Events:")

if not influence_results.empty:

    top_influence = influence_results.sort_values(
        "Absolute_Coefficient_Change",
        ascending=False
    ).groupby(
        ["Asset", "Predictor", "Horizon"]
    ).head(3).copy()

    numeric_columns = top_influence.select_dtypes(
        include="number"
    ).columns

    top_influence[numeric_columns] = (
        top_influence[numeric_columns].round(4)
    )

    print(top_influence.to_string(index=False))


# --------------------------------------------------
# 10. Save datasets
# --------------------------------------------------

results.to_csv(
    PROCESSED_DIR / "joint_macro_surprise_regressions.csv",
    index=False
)

vif_results.to_csv(
    PROCESSED_DIR / "macro_surprise_vif.csv",
    index=False
)

influence_results.to_csv(
    PROCESSED_DIR / "labour_market_influence_diagnostics.csv",
    index=False
)

sample_sizes.to_csv(
    PROCESSED_DIR / "joint_macro_model_sample_sizes.csv",
    index=False
)

print("\nJoint macroeconomic surprise models successfully saved.")


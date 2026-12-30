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

HAC_LAGS = 21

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

ALL_FEATURES = FINANCIAL_FEATURES + MACRO_FEATURES

MODELS = {
    "Historical Mean": [],
    "Financial Conditions": FINANCIAL_FEATURES,
    "Financial and Macro Conditions": ALL_FEATURES
}


# --------------------------------------------------
# 2. Load existing datasets
# --------------------------------------------------

market = pd.read_csv(
    PROCESSED_DIR / "market_returns.csv",
    parse_dates=["Date"]
)

macro = pd.read_csv(
    PROCESSED_DIR / "macro_features.csv",
    parse_dates=["Date"]
)

data = market.merge(
    macro,
    on="Date",
    how="outer",
    validate="one_to_one",
    indicator=True
)

print("\nDaily Dataset Merge Validation:")
print(data["_merge"].value_counts())

assert (data["_merge"] == "both").all()

data = (
    data.drop(columns="_merge")
    .sort_values("Date")
    .reset_index(drop=True)
)

assert data["Date"].is_unique

trading_dates = pd.DatetimeIndex(data["Date"])

data["Feature_As_Of_Date"] = data["Date"].shift(1)


# --------------------------------------------------
# 3. Financial condition features
# --------------------------------------------------

# One unit represents a 10-basis-point yield change

data["Prior_Treasury_Change_5D"] = (
    data["Treasury_10Y_Yield"]
    .diff(5)
    .shift(1)
    / 0.10
)

# One unit represents a five-point VIX change

data["Prior_VIX_Change_5D"] = (
    data["VIX"]
    .diff(5)
    .shift(1)
    / 5
)


# --------------------------------------------------
# 4. Macroeconomic condition features
# --------------------------------------------------

# Changes in YoY inflation and nominal GDP growth

data["Prior_Inflation_Momentum_63D"] = (
    data["CPI_YoY_Pct"]
    .diff(63)
    .shift(1)
)

data["Prior_GDP_Momentum_63D"] = (
    data["GDP_Nominal_YoY_Pct"]
    .diff(63)
    .shift(1)
)

# One unit represents a 25-basis-point change

data["Prior_FedFunds_Change_63D"] = (
    data["Federal_Funds_Rate"]
    .diff(63)
    .shift(1)
    / 0.25
)

# Percentage-point change in available unemployment

data["Prior_Unemployment_Change_63D"] = (
    data["Unemployment_Rate"]
    .diff(63)
    .shift(1)
)


# --------------------------------------------------
# 5. Construct daily asset-level panel
# --------------------------------------------------

asset_frames = []

for asset in ASSETS:

    return_column = f"{asset}_Daily_Return"

    asset_data = data[[
        "Date",
        "Feature_As_Of_Date",
        "Prior_Treasury_Change_5D",
        "Prior_VIX_Change_5D"
    ] + MACRO_FEATURES].copy()

    asset_data["Asset"] = asset

    # Dependent variable: current daily return

    asset_data["Return_Pct"] = data[return_column]

    # Previous trading day's return

    asset_data["Prior_Return_1D"] = (
        data[return_column].shift(1)
    )

    # Volatility using previously completed returns

    asset_data["Prior_Volatility_21D"] = (
        data[return_column]
        .rolling(window=21, min_periods=21)
        .std()
        .shift(1)
    )

    asset_frames.append(asset_data)

panel = pd.concat(
    asset_frames,
    ignore_index=True
)

assert not panel.duplicated(
    subset=["Date", "Asset"]
).any()

assert (
    panel["Feature_As_Of_Date"].isna()
    |
    (
        panel["Feature_As_Of_Date"] < panel["Date"]
    )
).all()

panel["Common_Sample_Eligible"] = np.isfinite(
    panel[ALL_FEATURES + ["Return_Pct"]]
).all(axis=1)

print("\nDaily Econometric Panel Shape:")
print(panel.shape)

print("\nMissing Feature Values:")
print(panel[ALL_FEATURES].isna().sum())


# --------------------------------------------------
# 6. Common model estimation sample
# --------------------------------------------------

common = panel[
    panel["Common_Sample_Eligible"]
].copy()

print("\nCommon Sample by Asset:")

print(
    common.groupby("Asset").agg(
        Observations=("Date", "size"),
        Start_Date=("Date", "min"),
        End_Date=("Date", "max")
    )
)

# Examine how much genuinely new lower-frequency
# macroeconomic information exists in the sample

common_dates = common[
    ["Date", "Feature_As_Of_Date"]
].drop_duplicates()

pit = pd.read_csv(
    PROCESSED_DIR / "point_in_time_data.csv",
    parse_dates=["Date"]
)

pit_sample = pit[
    pit["Date"].isin(common_dates["Feature_As_Of_Date"])
]

print("\nDistinct Available Macroeconomic Observation Periods:")

for series in ["CPI", "GDP", "FEDFUNDS", "UNRATE"]:

    column = f"{series}_Observation_Date"

    print(series, pit_sample[column].nunique())


# --------------------------------------------------
# 7. Estimate daily time-series models
# --------------------------------------------------

coefficient_records = []
model_records = []
residual_records = []

for asset, group in common.groupby("Asset"):

    group = group.sort_values("Date").reset_index(drop=True)

    # HAC lags must represent consecutive trading sessions

    positions = trading_dates.get_indexer(group["Date"])

    assert (positions >= 0).all()

    if not np.all(np.diff(positions) == 1):

        raise ValueError(
            f"Non-consecutive trading dates for {asset}."
        )

    for model_name, features in MODELS.items():

        if features:

            X = sm.add_constant(
                group[features],
                has_constant="add"
            )

        else:

            X = pd.DataFrame(
                {"const": np.ones(len(group))},
                index=group.index
            )

        y = group["Return_Pct"]

        if np.linalg.matrix_rank(X) < X.shape[1]:

            raise ValueError(
                f"Rank-deficient model: {asset}, {model_name}"
            )

        model = sm.OLS(y, X).fit(
            cov_type="HAC",
            cov_kwds={
                "maxlags": HAC_LAGS,
                "use_correction": True
            },
            use_t=True
        )

        confidence = model.conf_int()

        macro_joint_p = np.nan

        # Joint hypothesis: all macro coefficients equal zero

        if model_name == "Financial and Macro Conditions":

            restriction = np.zeros(
                (len(MACRO_FEATURES), len(X.columns))
            )

            for i, feature in enumerate(MACRO_FEATURES):

                position = X.columns.get_loc(feature)

                restriction[i, position] = 1

            macro_joint_p = float(
                np.asarray(
                    model.f_test(restriction).pvalue
                ).item()
            )

        model_records.append({
            "Asset": asset,
            "Model": model_name,
            "Observations": int(model.nobs),
            "R_Squared": model.rsquared,
            "Adjusted_R_Squared": model.rsquared_adj,
            "AIC": model.aic,
            "BIC": model.bic,

            "In_Sample_RMSE": np.sqrt(
                np.mean(model.resid ** 2)
            ),

            "Macro_Joint_P_Value": macro_joint_p
        })

        for feature in X.columns:

            coefficient_records.append({
                "Asset": asset,
                "Model": model_name,
                "Feature": feature,
                "Coefficient": model.params[feature],
                "HAC_Standard_Error": model.bse[feature],
                "P_Value": model.pvalues[feature],

                "CI_Lower_95": confidence.loc[feature, 0],

                "CI_Upper_95": confidence.loc[feature, 1]
            })

        residual_data = group[[
            "Date",
            "Feature_As_Of_Date",
            "Asset"
        ]].copy()

        residual_data["Model"] = model_name
        residual_data["Observed_Return"] = y.to_numpy()

        residual_data["Fitted_Return"] = (
            model.fittedvalues.to_numpy()
        )

        residual_data["Residual"] = model.resid.to_numpy()

        residual_records.append(residual_data)


# --------------------------------------------------
# 8. Create model results
# --------------------------------------------------

coefficients = pd.DataFrame(coefficient_records)

model_summary = pd.DataFrame(model_records)

residuals = pd.concat(
    residual_records,
    ignore_index=True
)


# --------------------------------------------------
# 9. Multiple-testing adjustment
# --------------------------------------------------

joint_mask = (
    model_summary["Model"]
    == "Financial and Macro Conditions"
)

model_summary["Macro_Joint_Holm_P"] = np.nan

joint_p = model_summary.loc[
    joint_mask,
    "Macro_Joint_P_Value"
]

assert len(joint_p) == 6

model_summary.loc[
    joint_mask,
    "Macro_Joint_Holm_P"
] = multipletests(
    joint_p,
    method="holm"
)[1]


# Adjust the 24 individual macroeconomic coefficients

coefficient_mask = (
    (
        coefficients["Model"]
        == "Financial and Macro Conditions"
    )
    & coefficients["Feature"].isin(MACRO_FEATURES)
)

coefficients["Macro_Holm_P"] = np.nan

macro_p = coefficients.loc[
    coefficient_mask,
    "P_Value"
]

assert len(macro_p) == 24

coefficients.loc[
    coefficient_mask,
    "Macro_Holm_P"
] = multipletests(
    macro_p,
    method="holm"
)[1]


# --------------------------------------------------
# 10. Model comparison
# --------------------------------------------------

print("\nModel Comparison — Adjusted R-Squared:")

print(
    model_summary.pivot(
        index="Asset",
        columns="Model",
        values="Adjusted_R_Squared"
    ).round(4)
)

print("\nModel Comparison — In-Sample RMSE:")

print(
    model_summary.pivot(
        index="Asset",
        columns="Model",
        values="In_Sample_RMSE"
    ).round(4)
)

print("\nJoint Significance of Macroeconomic Features:")

print(
    model_summary.loc[
        joint_mask,
        [
            "Asset",
            "Observations",
            "R_Squared",
            "Adjusted_R_Squared",
            "Macro_Joint_P_Value",
            "Macro_Joint_Holm_P"
        ]
    ].round(4).to_string(index=False)
)

print("\nMacroeconomic Coefficients:")

print(
    coefficients.loc[
        coefficient_mask
    ].pivot(
        index="Asset",
        columns="Feature",
        values="Coefficient"
    ).round(4)
)

print("\nSignificant Adjusted Macro Coefficients:")

print(
    coefficients[
        coefficients["Macro_Holm_P"] < 0.05
    ].round(4).to_string(index=False)
)


# --------------------------------------------------
# 11. Save datasets
# --------------------------------------------------

panel.to_csv(
    PROCESSED_DIR / "daily_econometric_panel.csv",
    index=False
)

coefficients.to_csv(
    PROCESSED_DIR / "daily_macro_model_coefficients.csv",
    index=False
)

model_summary.to_csv(
    PROCESSED_DIR / "daily_macro_model_summary.csv",
    index=False
)

residuals.to_csv(
    PROCESSED_DIR / "daily_macro_model_residuals.csv",
    index=False
)

print("\nDaily macroeconomic modelling successfully completed.")


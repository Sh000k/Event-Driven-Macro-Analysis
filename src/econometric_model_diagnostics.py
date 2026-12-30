from pathlib import Path
import warnings

import numpy as np
import pandas as pd
import statsmodels.api as sm

from statsmodels.tsa.stattools import adfuller, kpss

from statsmodels.stats.diagnostic import (
    acorr_ljungbox,
    het_arch
)

from statsmodels.stats.stattools import (
    jarque_bera,
    durbin_watson
)

from statsmodels.stats.outliers_influence import (
    variance_inflation_factor
)

from statsmodels.stats.multitest import multipletests

from statsmodels.tools.sm_exceptions import InterpolationWarning


# --------------------------------------------------
# 1. Configuration
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parents[1]

PROCESSED_DIR = BASE_DIR / "data" / "processed"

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

HAC_LAGS = [5, 21, 63]

BREAK_DATE = pd.Timestamp("2023-01-01")


# --------------------------------------------------
# 2. Load daily econometric datasets
# --------------------------------------------------

panel = pd.read_csv(
    PROCESSED_DIR / "daily_econometric_panel.csv",
    parse_dates=["Date", "Feature_As_Of_Date"]
)

saved_residuals = pd.read_csv(
    PROCESSED_DIR / "daily_macro_model_residuals.csv",
    parse_dates=["Date"]
)

common = panel[
    panel["Common_Sample_Eligible"]
].copy()

saved_residuals = saved_residuals[
    saved_residuals["Model"]
    == "Financial and Macro Conditions"
].copy()

assert not common.duplicated(
    subset=["Date", "Asset"]
).any()

stationarity_records = []
diagnostic_records = []
vif_records = []
hac_records = []
stability_records = []
break_records = []


# --------------------------------------------------
# 3. Stationarity diagnostics
# --------------------------------------------------

def test_stationarity(series, asset, feature):

    series = series.dropna()

    if series.nunique() < 2:

        return {
            "Asset": asset,
            "Feature": feature,
            "Status": "Constant series"
        }

    adf_result = adfuller(
        series,
        regression="c",
        autolag="AIC"
    )

    # KPSS p-values may be bounded by its
    # available statistical reference table

    with warnings.catch_warnings():

        warnings.simplefilter(
            "ignore",
            InterpolationWarning
        )

        kpss_result = kpss(
            series,
            regression="c",
            nlags="auto"
        )

    adf_p = adf_result[1]
    kpss_p = kpss_result[1]

    return {
        "Asset": asset,
        "Feature": feature,
        "Observations": len(series),
        "ADF_Statistic": adf_result[0],
        "ADF_P_Value": adf_p,
        "KPSS_Statistic": kpss_result[0],
        "KPSS_P_Value": kpss_p,

        "Both_Consistent_With_Stationarity": (
            adf_p < 0.05 and kpss_p >= 0.05
        ),

        "Status": "Estimated"
    }


# Shared macroeconomic and financial indicators
# only require one stationarity test each

shared_features = [
    "Prior_Treasury_Change_5D",
    "Prior_VIX_Change_5D"
] + MACRO_FEATURES

shared = common[
    common["Asset"] == "SPY"
].sort_values("Date")

for feature in shared_features:

    stationarity_records.append(
        test_stationarity(
            shared[feature],
            "Shared",
            feature
        )
    )


# --------------------------------------------------
# 4. HAC estimation helper
# --------------------------------------------------

def fit_hac(y, X, lags):

    return sm.OLS(y, X).fit(
        cov_type="HAC",
        cov_kwds={
            "maxlags": lags,
            "use_correction": True
        },
        use_t=True
    )


def joint_p_value(model, columns, restrictions):

    restriction_matrix = np.zeros(
        (len(restrictions), len(columns))
    )

    for i, feature in enumerate(restrictions):

        restriction_matrix[
            i, columns.get_loc(feature)
        ] = 1

    return float(
        np.asarray(
            model.f_test(restriction_matrix).pvalue
        ).item()
    )


# --------------------------------------------------
# 5. Asset-level econometric diagnostics
# --------------------------------------------------

for asset, group in common.groupby("Asset"):

    group = group.sort_values(
        "Date"
    ).reset_index(drop=True)

    for feature in [
        "Return_Pct",
        "Prior_Volatility_21D"
    ]:

        stationarity_records.append(
            test_stationarity(
                group[feature],
                asset,
                feature
            )
        )

    X = sm.add_constant(
        group[FEATURES],
        has_constant="add"
    )

    y = group["Return_Pct"]

    model = sm.OLS(y, X).fit()

    residuals = model.resid


    # --------------------------------------------------
    # 6. Verify saved residuals
    # --------------------------------------------------

    previous = saved_residuals[
        saved_residuals["Asset"] == asset
    ].sort_values("Date")

    assert len(previous) == len(group)

    assert np.array_equal(
        previous["Date"].to_numpy(),
        group["Date"].to_numpy()
    )

    assert np.allclose(
        previous["Residual"].to_numpy(),
        residuals.to_numpy(),
        atol=1e-8
    )


    # --------------------------------------------------
    # 7. Residual diagnostics
    # --------------------------------------------------

    ljung_box = acorr_ljungbox(
        residuals,
        lags=[5, 21],
        return_df=True
    )

    arch_stat, arch_p, _, _ = het_arch(
        residuals,
        nlags=5,
        ddof=len(FEATURES) + 1
    )

    jb_stat, jb_p, skewness, kurtosis = jarque_bera(
        residuals
    )

    diagnostic_records.append({
        "Asset": asset,
        "Observations": len(group),
        "Durbin_Watson": durbin_watson(residuals),

        "Ljung_Box_P_5": (
            ljung_box.loc[5, "lb_pvalue"]
        ),

        "Ljung_Box_P_21": (
            ljung_box.loc[21, "lb_pvalue"]
        ),

        "ARCH_LM_Statistic": arch_stat,
        "ARCH_LM_P_Value": arch_p,
        "Jarque_Bera": jb_stat,
        "Jarque_Bera_P_Value": jb_p,
        "Residual_Skewness": skewness,
        "Residual_Kurtosis": kurtosis
    })


    # --------------------------------------------------
    # 8. Multicollinearity diagnostics
    # --------------------------------------------------

    for index, feature in enumerate(
        FEATURES, start=1
    ):

        vif_records.append({
            "Asset": asset,
            "Feature": feature,
            "VIF": variance_inflation_factor(
                X.to_numpy(), index
            )
        })


    # --------------------------------------------------
    # 9. HAC lag sensitivity
    # --------------------------------------------------

    for lags in HAC_LAGS:

        robust_model = fit_hac(
            y, X, lags
        )

        macro_p = joint_p_value(
            robust_model,
            X.columns,
            MACRO_FEATURES
        )

        hac_records.append({
            "Asset": asset,
            "HAC_Lags": lags,
            "Macro_Joint_P_Value": macro_p
        })


    # --------------------------------------------------
    # 10. Subperiod coefficient stability
    # --------------------------------------------------

    periods = {
        "2021-2022": group[
            group["Date"] < BREAK_DATE
        ],

        "2023-2025": group[
            group["Date"] >= BREAK_DATE
        ]
    }

    for period_name, period_data in periods.items():

        X_period = sm.add_constant(
            period_data[FEATURES],
            has_constant="add"
        )

        y_period = period_data["Return_Pct"]

        if np.linalg.matrix_rank(
            X_period
        ) < X_period.shape[1]:

            print(f"Rank-deficient model: {asset}, {period_name}")
            continue

        period_model = fit_hac(
            y_period, X_period, 21
        )

        for feature in MACRO_FEATURES:

            stability_records.append({
                "Asset": asset,
                "Period": period_name,
                "Feature": feature,
                "Observations": len(period_data),

                "Coefficient": (
                    period_model.params[feature]
                ),

                "P_Value": (
                    period_model.pvalues[feature]
                ),

                "R_Squared": period_model.rsquared
            })


    # --------------------------------------------------
    # 11. Formal coefficient stability test
    # --------------------------------------------------

    # Allow intercept and all feature relationships
    # to change after the selected break date

    break_X = group[FEATURES].copy()

    break_X["Post_2023"] = (
        group["Date"] >= BREAK_DATE
    ).astype(int)

    for feature in FEATURES:

        break_X[f"Post_{feature}"] = (
            break_X[feature]
            * break_X["Post_2023"]
        )

    break_X = sm.add_constant(
        break_X,
        has_constant="add"
    )

    break_p = np.nan

    if np.linalg.matrix_rank(
        break_X
    ) == break_X.shape[1]:

        break_model = fit_hac(
            y, break_X, 21
        )

        macro_interactions = [
            f"Post_{feature}"
            for feature in MACRO_FEATURES
        ]

        break_p = joint_p_value(
            break_model,
            break_X.columns,
            macro_interactions
        )

    break_records.append({
        "Asset": asset,
        "Break_Date": BREAK_DATE,
        "Macro_Stability_P_Value": break_p
    })


# --------------------------------------------------
# 12. Construct diagnostic datasets
# --------------------------------------------------

stationarity = pd.DataFrame(stationarity_records)

diagnostics = pd.DataFrame(diagnostic_records)

vif_results = pd.DataFrame(vif_records)

hac_results = pd.DataFrame(hac_records)

stability = pd.DataFrame(stability_records)

break_results = pd.DataFrame(break_records)


# Adjust the six joint tests at each HAC lag length

hac_results["Macro_Joint_Holm_P"] = (
    hac_results.groupby("HAC_Lags")["Macro_Joint_P_Value"]
    .transform(
        lambda x: multipletests(
            x,
            method="holm"
        )[1]
    )
)

valid_break = break_results[
    "Macro_Stability_P_Value"
].notna()

break_results["Holm_Adjusted_P"] = np.where(
    valid_break,
    multipletests(
        break_results["Macro_Stability_P_Value"].fillna(1),
        method="holm"
    )[1],
    np.nan
)


# --------------------------------------------------
# 13. Compare subperiod coefficients
# --------------------------------------------------

stability_comparison = stability.pivot(
    index=["Asset", "Feature"],
    columns="Period",
    values="Coefficient"
).reset_index()

stability_comparison = stability_comparison.reindex(
    columns=["Asset", "Feature", "2021-2022", "2023-2025"]
)

stability_comparison["Sign_Consistent"] = (
    stability_comparison[
        ["2021-2022", "2023-2025"]
    ].notna().all(axis=1)
    &
    (
        np.sign(stability_comparison["2021-2022"])
        == np.sign(stability_comparison["2023-2025"])
    )
)


# --------------------------------------------------
# 14. Display diagnostics
# --------------------------------------------------

print("\nStationarity Diagnostics:")
print(stationarity.round(4).to_string(index=False))

print("\nResidual Diagnostics:")
print(diagnostics.round(4).to_string(index=False))

print("\nVariance Inflation Factors:")

print(
    vif_results.pivot(
        index="Feature",
        columns="Asset",
        values="VIF"
    ).round(3)
)

print("\nHAC Lag Sensitivity — Joint Macro P-Values:")

print(
    hac_results.pivot(
        index="Asset",
        columns="HAC_Lags",
        values="Macro_Joint_P_Value"
    ).round(4)
)

print("\nHolm-Adjusted HAC Sensitivity:")

print(
    hac_results.pivot(
        index="Asset",
        columns="HAC_Lags",
        values="Macro_Joint_Holm_P"
    ).round(4)
)

print("\nMacroeconomic Coefficient Stability:")

print(
    stability_comparison.round(4).to_string(index=False)
)

print("\nFormal Macroeconomic Stability Tests:")

print(
    break_results.round(4).to_string(index=False)
)


# --------------------------------------------------
# 15. Save diagnostic datasets
# --------------------------------------------------

stationarity.to_csv(
    PROCESSED_DIR / "econometric_stationarity_tests.csv",
    index=False
)

diagnostics.to_csv(
    PROCESSED_DIR / "econometric_residual_diagnostics.csv",
    index=False
)

vif_results.to_csv(
    PROCESSED_DIR / "daily_model_vif.csv",
    index=False
)

hac_results.to_csv(
    PROCESSED_DIR / "econometric_hac_sensitivity.csv",
    index=False
)

stability.to_csv(
    PROCESSED_DIR / "econometric_subperiod_coefficients.csv",
    index=False
)

stability_comparison.to_csv(
    PROCESSED_DIR / "econometric_coefficient_stability.csv",
    index=False
)

break_results.to_csv(
    PROCESSED_DIR / "econometric_stability_tests.csv",
    index=False
)

print("\nEconometric diagnostics successfully completed.")


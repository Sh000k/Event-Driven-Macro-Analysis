from pathlib import Path

import numpy as np
import pandas as pd


# ============================================================
# 1. CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
RAW_DIR = PROJECT_ROOT / "data" / "raw"

CALIBRATION_START = pd.Timestamp("2021-01-01")
CALIBRATION_END = pd.Timestamp("2024-12-31")

N_SIMULATIONS = 100_000
RANDOM_SEED = 20261226

ASSETS = ["SPY", "QQQ", "TLT", "GLD", "USO", "UUP"]

RETURN_COLUMNS = [
    f"{asset}_Daily_Return"
    for asset in ASSETS
]

OUTCOME_COLUMNS = RETURN_COLUMNS + ["VIX_Change_PP"]

rng = np.random.default_rng(RANDOM_SEED)


# ============================================================
# 2. LOAD MARKET RETURNS
# ============================================================

market = pd.read_csv(
    PROCESSED_DIR / "market_returns.csv"
)

market["Date"] = pd.to_datetime(
    market["Date"]
).dt.normalize()

market = (
    market[["Date"] + RETURN_COLUMNS]
    .sort_values("Date")
    .reset_index(drop=True)
)

if market["Date"].duplicated().any():

    raise ValueError("Duplicate market trading dates.")

trading_dates = pd.DatetimeIndex(market["Date"])


# ============================================================
# 3. RECOVER ORIGINAL VIX OBSERVATIONS
# ============================================================

pit = pd.read_csv(
    PROCESSED_DIR / "point_in_time_data.csv"
)

vix = pit[
    ["VIX_Observation_Date", "VIX_Initial_Value"]
].copy()

vix["VIX_Observation_Date"] = pd.to_datetime(
    vix["VIX_Observation_Date"],
    errors="coerce"
).dt.normalize()

vix["VIX_Initial_Value"] = pd.to_numeric(
    vix["VIX_Initial_Value"],
    errors="coerce"
)

vix = vix.dropna()

conflicting_vix = (
    vix.groupby("VIX_Observation_Date")
    ["VIX_Initial_Value"]
    .nunique()
)

if (conflicting_vix > 1).any():

    raise ValueError(
        "Conflicting original VIX observations."
    )

vix = (
    vix.drop_duplicates("VIX_Observation_Date")
    .rename(columns={
        "VIX_Observation_Date": "Date",
        "VIX_Initial_Value": "VIX_Close"
    })
)

market = market.merge(
    vix,
    on="Date",
    how="left",
    validate="one_to_one"
)

market["Prior_VIX"] = market["VIX_Close"].shift(1)

market["VIX_Change_PP"] = (
    market["VIX_Close"] - market["Prior_VIX"]
)

print("\nMarket and VIX Dataset Shape:")
print(market.shape)

print("\nMissing Contemporaneous VIX Observations:")
print(market["VIX_Close"].isna().sum())


# ============================================================
# 4. LOAD ECONOMIC ANNOUNCEMENTS
# ============================================================

calendar = pd.read_csv(
    PROCESSED_DIR / "economic_event_calendar.csv"
)

calendar["Release_Date"] = pd.to_datetime(
    calendar["Release_Date"]
).dt.normalize()

calendar["Candidate_Event_Trading_Date"] = pd.to_datetime(
    calendar["Candidate_Event_Trading_Date"]
).dt.normalize()

calendar = calendar.rename(columns={
    "Candidate_Event_Trading_Date": "Event_Trading_Date",
    "Event_Type": "Report"
})

calendar = calendar[
    [
        "Release_Date",
        "Event_Trading_Date",
        "Report"
    ]
].copy()


# ============================================================
# 5. LOAD MONETARY POLICY COMMUNICATIONS
# ============================================================

mps = pd.read_csv(
    RAW_DIR / "mps.csv"
)

minutes = pd.read_csv(
    RAW_DIR / "mps_minutes.csv"
)

mps["Release_Date"] = pd.to_datetime(
    mps["Date"]
).dt.normalize()

minutes["Release_Date"] = pd.to_datetime(
    minutes["Date"]
).dt.normalize()

mps["ME"] = pd.to_numeric(
    mps["ME"],
    errors="coerce"
)

# ME is expressed in percentage points in our source.
# Multiplication by 100 converts it into basis points.

mps["Monetary_Surprise_BPS"] = mps["ME"] * 100


def map_announcement_dates(data, report):

    data = data.copy()

    data = data.loc[
        data["Release_Date"].between(
            trading_dates.min(),
            trading_dates.max()
        )
    ].copy()

    mapped_dates = []

    for date in data["Release_Date"]:

        position = trading_dates.searchsorted(date)

        if position < len(trading_dates):

            mapped_dates.append(
                trading_dates[position]
            )

        else:

            mapped_dates.append(pd.NaT)

    data["Event_Trading_Date"] = mapped_dates

    data["Report"] = report

    return data[
        [
            "Release_Date",
            "Event_Trading_Date",
            "Report"
        ]
    ]


policy_calendar = map_announcement_dates(
    mps,
    "Monetary Policy"
)

minutes_calendar = map_announcement_dates(
    minutes,
    "FOMC Minutes"
)

expanded_calendar = pd.concat(
    [
        calendar,
        policy_calendar,
        minutes_calendar
    ],
    ignore_index=True
)

expanded_calendar = (
    expanded_calendar.drop_duplicates()
    .sort_values("Release_Date")
)

expanded_calendar["Same_Day_Announcements"] = (
    expanded_calendar
    .groupby("Event_Trading_Date")
    ["Report"]
    .transform("count")
)

expanded_calendar["Trading_Day_Release"] = (
    expanded_calendar["Release_Date"]
    == expanded_calendar["Event_Trading_Date"]
)

print("\nExpanded Announcement Calendar:")

print(
    expanded_calendar["Report"].value_counts()
)


# ============================================================
# 6. LOAD CPI SURPRISES
# ============================================================

cpi = pd.read_csv(
    PROCESSED_DIR / "cpi_surprises_validated.csv"
)

cpi["Release_Date"] = pd.to_datetime(
    cpi["Release_Date"]
).dt.normalize()

cpi["Headline_Surprise_PP"] = pd.to_numeric(
    cpi["Headline_Surprise_PP"],
    errors="coerce"
)

cpi["Core_Surprise_PP"] = pd.to_numeric(
    cpi["Core_Surprise_PP"],
    errors="coerce"
)

# Scale coefficients per 0.1 percentage-point shock.

cpi["Headline_Surprise_Scaled"] = (
    cpi["Headline_Surprise_PP"] / 0.1
)

cpi["Core_Surprise_Scaled"] = (
    cpi["Core_Surprise_PP"] / 0.1
)

# Scale monetary policy coefficients per 10 bps.

mps["Monetary_Surprise_Scaled"] = (
    mps["Monetary_Surprise_BPS"] / 10
)

cpi_events = expanded_calendar.loc[
    expanded_calendar["Report"] == "CPI"
].merge(
    cpi[
        [
            "Release_Date",
            "Headline_Surprise_Scaled",
            "Core_Surprise_Scaled"
        ]
    ],
    on="Release_Date",
    how="left",
    validate="one_to_one"
)

policy_events = expanded_calendar.loc[
    expanded_calendar["Report"] == "Monetary Policy"
].merge(
    mps[
        [
            "Release_Date",
            "Monetary_Surprise_Scaled"
        ]
    ],
    on="Release_Date",
    how="left",
    validate="one_to_one"
)


# ============================================================
# 7. CREATE MODEL CALIBRATION SAMPLES
# ============================================================

MODEL_SPECS = {
    "Inflation": {
        "events": cpi_events,
        "predictors": [
            "Headline_Surprise_Scaled",
            "Core_Surprise_Scaled"
        ]
    },
    "Monetary Policy": {
        "events": policy_events,
        "predictors": [
            "Monetary_Surprise_Scaled"
        ]
    }
}

calibration_samples = {}
sample_audit_records = []

for report, spec in MODEL_SPECS.items():

    predictors = spec["predictors"]

    events = spec["events"].merge(
        market,
        left_on="Event_Trading_Date",
        right_on="Date",
        how="left",
        validate="many_to_one"
    )

    events["Report"] = report

    within_period = events["Release_Date"].between(
        CALIBRATION_START,
        CALIBRATION_END
    )

    complete_inputs = np.isfinite(
        events[
            predictors + OUTCOME_COLUMNS
        ].to_numpy(dtype=float)
    ).all(axis=1)

    events["Sample_Status"] = np.select(
        [
            ~within_period,
            ~events["Trading_Day_Release"],
            events["Same_Day_Announcements"] > 1,
            ~complete_inputs
        ],
        [
            "Outside Calibration Period",
            "Non-Trading-Day Release",
            "Same-Day Announcement Overlap",
            "Missing Model Inputs"
        ],
        default="Included"
    )

    selected = events.loc[
        events["Sample_Status"] == "Included"
    ].copy()

    calibration_samples[report] = selected

    sample_audit_records.append(events)

sample_audit = pd.concat(
    sample_audit_records,
    ignore_index=True
)

print("\nCalibration Sample Audit:")

print(
    pd.crosstab(
        sample_audit["Report"],
        sample_audit["Sample_Status"]
    ).to_string()
)

print("\nCalibration Sample Sizes:")

for report, sample in calibration_samples.items():

    print(
        f"{report}: {len(sample)} events"
    )


# ============================================================
# 8. ESTIMATE MULTIVARIATE MARKET RESPONSE MODELS
# ============================================================

models = {}

coefficient_records = []
residual_records = []
model_diagnostics_records = []

for report, sample in calibration_samples.items():

    predictors = MODEL_SPECS[report]["predictors"]

    X = np.column_stack([
        np.ones(len(sample)),
        sample[predictors].to_numpy(dtype=float)
    ])

    Y = sample[OUTCOME_COLUMNS].to_numpy(
        dtype=float
    )

    n = len(Y)
    k = X.shape[1]

    if n < 20 or n <= k:

        raise ValueError(
            f"Insufficient calibration events for {report}: {n}"
        )

    if np.linalg.matrix_rank(X) != k:

        raise ValueError(
            f"Rank-deficient design matrix for {report}."
        )

    coefficients = np.linalg.lstsq(
        X,
        Y,
        rcond=None
    )[0]

    fitted = X @ coefficients

    raw_residuals = Y - fitted

    # Degrees-of-freedom variance adjustment
    residuals = (
        raw_residuals
        - raw_residuals.mean(axis=0)
    ) * np.sqrt(n / (n - k))

    models[report] = {
        "coefficients": coefficients,
        "residuals": residuals,
        "predictors": predictors,
        "X": X
    }

    coefficient_names = ["Intercept"] + predictors

    for index, outcome in enumerate(OUTCOME_COLUMNS):

        for j, predictor in enumerate(
            coefficient_names
        ):

            coefficient_records.append({
                "Report": report,
                "Outcome": outcome,
                "Predictor": predictor,
                "Coefficient": coefficients[j, index]
            })

        sse = np.sum(raw_residuals[:, index] ** 2)

        sst = np.sum(
            (
                Y[:, index] - Y[:, index].mean()
            ) ** 2
        )

        r_squared = (
            1 - sse / sst
            if sst > 0
            else np.nan
        )

        model_diagnostics_records.append({
            "Report": report,
            "Outcome": outcome,
            "Observations": n,
            "Predictors": k - 1,
            "R_Squared": r_squared,
            "Condition_Number": np.linalg.cond(X),
            "Residual_Scaling_Factor":
                np.sqrt(n / (n - k))
        })

    for row_index, residual_vector in enumerate(
        residuals
    ):

        residual_records.append({
            "Report": report,
            "Release_Date": sample.iloc[row_index][
                "Release_Date"
            ],
            **dict(zip(
                OUTCOME_COLUMNS,
                residual_vector
            ))
        })

coefficients_df = pd.DataFrame(coefficient_records)

residuals_df = pd.DataFrame(residual_records)

model_diagnostics = pd.DataFrame(
    model_diagnostics_records
)

print("\nConditional Market Response Coefficients:")

print(
    coefficients_df.pivot_table(
        index=["Report", "Outcome"],
        columns="Predictor",
        values="Coefficient"
    ).round(4).to_string()
)

print("\nCalibration Model Diagnostics:")

print(
    model_diagnostics.round(4).to_string(index=False)
)


# ============================================================
# 9. DEFINE HYPOTHETICAL MACROECONOMIC SHOCKS
# ============================================================

scenarios = [

    ("Inflation", "Large Downside CPI", [-2.0, -2.0]),
    ("Inflation", "Moderate Downside CPI", [-1.0, -1.0]),
    ("Inflation", "CPI In Line", [0.0, 0.0]),
    ("Inflation", "Moderate Upside CPI", [1.0, 1.0]),
    ("Inflation", "Large Upside CPI", [2.0, 2.0]),

    ("Monetary Policy", "Large Dovish Shock", [-0.5]),
    ("Monetary Policy", "Moderate Dovish Shock", [-0.2]),
    ("Monetary Policy", "Neutral Policy Shock", [0.0]),
    ("Monetary Policy", "Moderate Hawkish Shock", [0.2]),
    ("Monetary Policy", "Large Hawkish Shock", [0.5])
]

# CPI scaled values of 1 and 2 represent
# 0.1 and 0.2 percentage-point surprises.
#
# Monetary scaled values of 0.2 and 0.5
# represent 2 and 5 basis-point shocks.


# ============================================================
# 10. CREATE COMMON RESIDUAL DRAWS
# ============================================================

residual_draws = {}

for report, model in models.items():

    indices = rng.integers(
        low=0,
        high=len(model["residuals"]),
        size=N_SIMULATIONS
    )

    residual_draws[report] = (
        model["residuals"][indices]
    )

# Within each report, the same draws are used across
# scenarios to make shock comparisons more consistent.


# ============================================================
# 11. RISK METRIC FUNCTION
# ============================================================

def calculate_risk_metrics(returns):

    returns = np.asarray(returns, dtype=float)

    if not np.isfinite(returns).all():

        raise ValueError("Non-finite simulation outcomes.")

    tail_count = max(
        1,
        int(np.ceil(len(returns) * 0.05))
    )

    worst_returns = np.partition(
        returns,
        tail_count - 1
    )[:tail_count]

    return {
        "Expected_Return_Pct": returns.mean(),

        "Median_Return_Pct": np.median(returns),

        "Standard_Deviation_Pct": returns.std(ddof=1),

        "Probability_Of_Loss_Pct": (
            np.mean(returns < 0) * 100
        ),

        "Probability_Loss_Above_2Pct": (
            np.mean(returns < -2) * 100
        ),

        "P05_Return_Pct": np.quantile(returns, 0.05),

        "P95_Return_Pct": np.quantile(returns, 0.95),

        "VaR_95_Loss_Pct": (
            -np.quantile(returns, 0.05)
        ),

        "Expected_Shortfall_95_Loss_Pct": (
            -worst_returns.mean()
        )
    }


# ============================================================
# 12. SIMULATE MACROECONOMIC SCENARIOS
# ============================================================

risk_records = []
vix_records = []
definition_records = []
path_samples = []
correlation_records = []

for scenario_id, (
    report, scenario_name, shocks
) in enumerate(scenarios, start=1):

    model = models[report]

    shock_vector = np.array(
        [1.0] + shocks
    )

    conditional_mean = (
        shock_vector @ model["coefficients"]
    )

    simulated = (
        conditional_mean
        + residual_draws[report]
    )

    asset_simulations = simulated[:, :len(ASSETS)]

    simulated_vix = simulated[:, -1]

    portfolio_returns = asset_simulations.mean(
        axis=1
    )

    # Check whether specified shocks fall within
    # observed marginal calibration ranges.

    calibration_shocks = model["X"][:, 1:]

    shock_array = np.asarray(shocks)

    within_marginal_range = bool(
        (
            (shock_array >= calibration_shocks.min(axis=0))
            & (
                shock_array
                <= calibration_shocks.max(axis=0)
            )
        ).all()
    )

    nearest_distance = np.linalg.norm(
        calibration_shocks - shock_array,
        axis=1
    ).min()

    definition_records.append({
        "Scenario_ID": scenario_id,
        "Report": report,
        "Scenario": scenario_name,

        "Headline_CPI_Shock_PP": (
            shocks[0] * 0.1
            if report == "Inflation"
            else np.nan
        ),

        "Core_CPI_Shock_PP": (
            shocks[1] * 0.1
            if report == "Inflation"
            else np.nan
        ),

        "Monetary_Shock_BPS": (
            shocks[0] * 10
            if report == "Monetary Policy"
            else np.nan
        ),

        "Within_Observed_Marginal_Range":
            within_marginal_range,

        "Nearest_Historical_Shock_Distance":
            nearest_distance,

        "Calibration_Events":
            len(calibration_samples[report])
    })

    for asset_index, asset in enumerate(ASSETS):

        metrics = calculate_risk_metrics(
            asset_simulations[:, asset_index]
        )

        risk_records.append({
            "Scenario_ID": scenario_id,
            "Report": report,
            "Scenario": scenario_name,
            "Asset": asset,
            "Simulations": N_SIMULATIONS,
            "Model_Conditional_Mean_Pct":
                conditional_mean[asset_index],
            **metrics
        })

    portfolio_metrics = calculate_risk_metrics(
        portfolio_returns
    )

    risk_records.append({
        "Scenario_ID": scenario_id,
        "Report": report,
        "Scenario": scenario_name,
        "Asset": "Equal_Weight_Portfolio",
        "Simulations": N_SIMULATIONS,
        "Model_Conditional_Mean_Pct":
            conditional_mean[:len(ASSETS)].mean(),
        **portfolio_metrics
    })

    vix_records.append({
        "Scenario_ID": scenario_id,
        "Report": report,
        "Scenario": scenario_name,
        "Mean_VIX_Change_PP": simulated_vix.mean(),

        "P05_VIX_Change_PP": np.quantile(
            simulated_vix, 0.05
        ),

        "P95_VIX_Change_PP": np.quantile(
            simulated_vix, 0.95
        ),

        "Probability_VIX_Rises_Pct": (
            np.mean(simulated_vix > 0) * 100
        )
    })

    historical_correlation = np.corrcoef(
        model["residuals"], rowvar=False
    )

    simulated_correlation = np.corrcoef(
        simulated, rowvar=False
    )

    correlation_records.append({
        "Scenario_ID": scenario_id,
        "Report": report,
        "Scenario": scenario_name,

        "Maximum_Residual_Correlation_Error": (
            np.abs(
                historical_correlation
                - simulated_correlation
            ).max()
        )
    })

    # Retain a limited sample of paths for visualisation.
    # All risk calculations above use 100,000 draws.

    sample_paths = pd.DataFrame(
        simulated[:2000],
        columns=OUTCOME_COLUMNS
    )

    sample_paths["Scenario_ID"] = scenario_id
    sample_paths["Report"] = report
    sample_paths["Scenario"] = scenario_name

    sample_paths["Simulation_ID"] = np.arange(
        1, len(sample_paths) + 1
    )

    sample_paths["Equal_Weight_Return_Pct"] = (
        portfolio_returns[:2000]
    )

    path_samples.append(sample_paths)


# ============================================================
# 13. COMBINE SIMULATION OUTPUTS
# ============================================================

risk_results = pd.DataFrame(risk_records)

vix_results = pd.DataFrame(vix_records)

scenario_definitions = pd.DataFrame(
    definition_records
)

correlation_validation = pd.DataFrame(
    correlation_records
)

sampled_paths = pd.concat(
    path_samples,
    ignore_index=True
)

print("\nScenario Risk Dataset Shape:")
print(risk_results.shape)

print("\nSampled Scenario Paths Shape:")
print(sampled_paths.shape)

print("\nScenario Definitions:")

print(
    scenario_definitions.round(4).to_string(index=False)
)


# ============================================================
# 14. PRINT CROSS-ASSET EXPECTED RETURNS
# ============================================================

print("\nExpected Cross-Asset Scenario Returns (%):")

expected_returns = risk_results.pivot(
    index=["Report", "Scenario"],
    columns="Asset",
    values="Expected_Return_Pct"
)

print(
    expected_returns.round(3).to_string()
)

print("\nScenario Probability of Negative Returns (%):")

loss_probabilities = risk_results.pivot(
    index=["Report", "Scenario"],
    columns="Asset",
    values="Probability_Of_Loss_Pct"
)

print(
    loss_probabilities.round(2).to_string()
)


# ============================================================
# 15. PORTFOLIO RISK SUMMARY
# ============================================================

portfolio_summary = risk_results.loc[
    risk_results["Asset"] == "Equal_Weight_Portfolio"
].copy()

print("\nEqual-Weight Portfolio Scenario Risk:")

print(
    portfolio_summary[
        [
            "Report",
            "Scenario",
            "Expected_Return_Pct",
            "Standard_Deviation_Pct",
            "Probability_Of_Loss_Pct",
            "VaR_95_Loss_Pct",
            "Expected_Shortfall_95_Loss_Pct"
        ]
    ].round(4).to_string(index=False)
)

print("\nSimulated VIX Responses:")

print(
    vix_results.round(4).to_string(index=False)
)


# ============================================================
# 16. FINAL VALIDATION
# ============================================================

validation = {

    "Inflation_Calibration_Events":
        len(calibration_samples["Inflation"]),

    "Monetary_Policy_Calibration_Events":
        len(calibration_samples["Monetary Policy"]),

    "Total_Scenarios":
        len(scenario_definitions),

    "Simulations_Per_Scenario":
        N_SIMULATIONS,

    "Total_Simulations":
        len(scenario_definitions) * N_SIMULATIONS,

    "Risk_Summary_Observations":
        len(risk_results),

    "Scenario_Paths_Saved":
        len(sampled_paths),

    "Out_Of_Range_Scenarios": int(
        (
            ~scenario_definitions[
                "Within_Observed_Marginal_Range"
            ]
        ).sum()
    ),

    "Calibration_Date_Violations": sum(
        int(
            (
                ~sample["Release_Date"].between(
                    CALIBRATION_START,
                    CALIBRATION_END
                )
            ).sum()
        )
        for sample in calibration_samples.values()
    ),

    "2025_Calibration_Observations": sum(
        int(
            (
                sample["Release_Date"].dt.year
                == 2025
            ).sum()
        )
        for sample in calibration_samples.values()
    ),

    "Non_Finite_Scenario_Risk_Values": int(
        (~np.isfinite(
            risk_results[
                [
                    "Expected_Return_Pct",
                    "Standard_Deviation_Pct",
                    "VaR_95_Loss_Pct",
                    "Expected_Shortfall_95_Loss_Pct"
                ]
            ].to_numpy()
        )).sum()
    ),

    "Maximum_Residual_Correlation_Error": (
        correlation_validation[
            "Maximum_Residual_Correlation_Error"
        ].max()
    ),

    "Random_Seed": RANDOM_SEED
}

print("\nCross-Asset Scenario Simulation Validation:")

for key, value in validation.items():

    print(f"{key}: {value}")

if (
    validation["Calibration_Date_Violations"] != 0
    or validation["2025_Calibration_Observations"] != 0
    or validation[
        "Non_Finite_Scenario_Risk_Values"
    ] != 0
    or len(risk_results) != len(scenarios) * 7
):

    raise RuntimeError(
        "Macro scenario simulation validation failed."
    )


# ============================================================
# 17. SAVE DATASETS
# ============================================================

outputs = {
    "macro_scenario_calibration_audit.csv":
        sample_audit,

    "macro_scenario_coefficients.csv":
        coefficients_df,

    "macro_scenario_residuals.csv":
        residuals_df,

    "macro_scenario_model_diagnostics.csv":
        model_diagnostics,

    "macro_scenario_definitions.csv":
        scenario_definitions,

    "macro_scenario_risk_summary.csv":
        risk_results,

    "macro_scenario_portfolio_summary.csv":
        portfolio_summary,

    "macro_scenario_vix_summary.csv":
        vix_results,

    "macro_scenario_sample_paths.csv":
        sampled_paths,

    "macro_scenario_correlation_validation.csv":
        correlation_validation,

    "macro_scenario_validation.csv":
        pd.DataFrame([validation])
}

for filename, dataframe in outputs.items():

    dataframe.to_csv(
        PROCESSED_DIR / filename,
        index=False
    )

print("\nDatasets Saved:")
print(len(outputs))

print(
    "\nCross-asset macroeconomic scenario "
    "simulation successfully completed."
)


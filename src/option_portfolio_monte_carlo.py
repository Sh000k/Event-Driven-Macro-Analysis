
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import ndtr


# ============================================================
# 1. Configuration
# ============================================================

ROOT = Path(__file__).resolve().parents[1]
PROCESSED = ROOT / "data" / "processed"

RANDOM_SEED = 20261226
N_SIMULATIONS = 100_000

S0 = 100.0
K = 100.0

R = 0.04
Q = 0.015
SIGMA0 = 0.20

T0 = 30 / 365
T1 = 29 / 365

MIN_VOLATILITY = 0.01

TRANSMISSION_FACTORS = [0.0, 0.5, 1.0]

ASSETS = ["SPY", "QQQ", "TLT", "GLD", "USO", "UUP"]

OUTCOMES = [
    f"{asset}_Daily_Return"
    for asset in ASSETS
] + ["VIX_Change_PP"]

STRATEGIES = [
    "Long Call",
    "Long Put",
    "Long Straddle",
    "Delta-Hedged Straddle",
]


# ============================================================
# 2. Load macroeconomic scenario data
# ============================================================

definitions = pd.read_csv(
    PROCESSED / "macro_scenario_definitions.csv"
)

paths = pd.read_csv(
    PROCESSED / "macro_scenario_sample_paths.csv"
)

print("Scenario Definitions Shape:")
print(definitions.shape)

print("\nSaved Scenario Paths Shape:")
print(paths.shape)


# Allow common naming conventions used in earlier scripts.

for asset in ASSETS:

    canonical = f"{asset}_Daily_Return"

    candidates = [
        canonical,
        f"{asset}_Return_Pct",
        f"{asset}_Return",
        f"Simulated_{asset}_Return_Pct",
        f"Simulated_{asset}_Daily_Return",
        f"Simulated_{asset}_Return",
        asset,
    ]

    if canonical not in paths.columns:

        for candidate in candidates:

            if candidate in paths.columns:

                paths = paths.rename(
                    columns={candidate: canonical}
                )

                break


if "VIX_Change_PP" not in paths.columns:

    for candidate in [
        "Simulated_VIX_Change_PP",
        "VIX_Change",
    ]:

        if candidate in paths.columns:

            paths = paths.rename(
                columns={candidate: "VIX_Change_PP"}
            )

            break


required_columns = ["Scenario_ID"] + OUTCOMES

missing_columns = [
    column
    for column in required_columns
    if column not in paths.columns
]

if missing_columns:

    print("\nAvailable Path Columns:")
    print(paths.columns.tolist())

    raise ValueError(
        f"Missing path columns: {missing_columns}"
    )


if definitions["Scenario_ID"].duplicated().any():

    raise ValueError("Duplicate scenario definitions detected.")


for column in OUTCOMES:

    paths[column] = pd.to_numeric(
        paths[column],
        errors="coerce",
    )


if not np.isfinite(
    paths[OUTCOMES].to_numpy()
).all():

    raise ValueError(
        "Missing or non-finite scenario outcomes."
    )


# ============================================================
# 3. Black-Scholes pricing function
# ============================================================

def black_scholes_prices(S, K, T, r, q, sigma):

    S = np.asarray(S, dtype=float)
    sigma = np.asarray(sigma, dtype=float)

    if np.any(S <= 0) or np.any(sigma <= 0):

        raise ValueError(
            "Underlying prices and volatility must be positive."
        )

    d1 = (
        np.log(S / K)
        + (r - q + 0.5 * sigma**2) * T
    ) / (sigma * np.sqrt(T))

    d2 = d1 - sigma * np.sqrt(T)

    call_price = (
        S * np.exp(-q * T) * ndtr(d1)
        - K * np.exp(-r * T) * ndtr(d2)
    )

    put_price = (
        K * np.exp(-r * T) * ndtr(-d2)
        - S * np.exp(-q * T) * ndtr(-d1)
    )

    return call_price, put_price


# ============================================================
# 4. Analytical Greeks
# ============================================================

def calculate_greeks(S, K, T, r, q, sigma):

    d1 = (
        np.log(S / K)
        + (r - q + 0.5 * sigma**2) * T
    ) / (sigma * np.sqrt(T))

    d2 = d1 - sigma * np.sqrt(T)

    pdf = np.exp(-0.5 * d1**2) / np.sqrt(2 * np.pi)

    discounted_spot = S * np.exp(-q * T)

    call_delta = np.exp(-q * T) * ndtr(d1)

    put_delta = np.exp(-q * T) * (
        ndtr(d1) - 1
    )

    gamma = (
        np.exp(-q * T) * pdf
        / (S * sigma * np.sqrt(T))
    )

    # Vega per one percentage-point volatility change.

    vega = (
        discounted_spot * pdf * np.sqrt(T)
    ) / 100

    common_theta = (
        -discounted_spot * pdf * sigma
        / (2 * np.sqrt(T))
    )

    call_theta = (
        common_theta
        - r * K * np.exp(-r * T) * ndtr(d2)
        + q * discounted_spot * ndtr(d1)
    ) / 365

    put_theta = (
        common_theta
        + r * K * np.exp(-r * T) * ndtr(-d2)
        - q * discounted_spot * ndtr(-d1)
    ) / 365

    return {
        "Call_Delta": call_delta,
        "Put_Delta": put_delta,
        "Gamma": gamma,
        "Vega_Per_1PP": vega,
        "Call_Theta_Per_Day": call_theta,
        "Put_Theta_Per_Day": put_theta,
    }


call0, put0 = black_scholes_prices(
    S0, K, T0, R, Q, SIGMA0
)

greeks = calculate_greeks(
    S0, K, T0, R, Q, SIGMA0
)

straddle0 = call0 + put0

straddle_delta = (
    greeks["Call_Delta"]
    + greeks["Put_Delta"]
)

print("\nBaseline Option Prices:")
print(f"Call: {call0:.6f}")
print(f"Put: {put0:.6f}")
print(f"Straddle: {straddle0:.6f}")
print(f"Straddle Delta: {straddle_delta:.6f}")


# Compare against Milestone 6B results.

assert np.isclose(call0, 2.385961, atol=1e-6)
assert np.isclose(put0, 2.180945, atol=1e-6)

assert np.isclose(
    greeks["Gamma"],
    0.069347,
    atol=1e-6,
)


# ============================================================
# 5. Reconstruct empirical scenario support
# ============================================================

supports = {}
support_audit = []

report_reference_support = {}

for scenario in definitions.itertuples(index=False):

    scenario_paths = paths.loc[
        paths["Scenario_ID"] == scenario.Scenario_ID,
        OUTCOMES,
    ]

    if scenario_paths.empty:

        raise ValueError(
            f"No saved paths for scenario {scenario.Scenario_ID}"
        )

    # Each distinct joint outcome represents one residual state.
    # Retain the complete cross-asset vector.

    support = (
        scenario_paths
        .round(10)
        .drop_duplicates()
        .sort_values(OUTCOMES)
        .reset_index(drop=True)
    )

    expected_states = int(scenario.Calibration_Events)

    recovered_states = len(support)

    if recovered_states != expected_states:

        raise ValueError(
            f"Scenario {scenario.Scenario_ID}: "
            f"expected {expected_states} distinct residual states, "
            f"recovered {recovered_states}. "
            "Inspect the original residual dataset before continuing."
        )

    values = support.to_numpy(dtype=float)

    # Verify that the underlying residual distribution
    # is identical across scenarios within each report.

    centred_values = values - values.mean(axis=0)

    if scenario.Report not in report_reference_support:

        report_reference_support[
            scenario.Report
        ] = centred_values

        support_error = 0.0

    else:

        reference = report_reference_support[
            scenario.Report
        ]

        support_error = np.max(
            np.abs(centred_values - reference)
        )

        if support_error > 1e-6:

            raise ValueError(
                f"Inconsistent residual support for "
                f"{scenario.Report}: {support_error}"
            )

    supports[scenario.Scenario_ID] = support

    support_audit.append({
        "Scenario_ID": scenario.Scenario_ID,
        "Report": scenario.Report,
        "Scenario": scenario.Scenario,
        "Saved_Paths": len(scenario_paths),
        "Expected_Residual_States": expected_states,
        "Recovered_Residual_States": recovered_states,
        "Support_Error": support_error,
        "Passed": True,
    })


support_audit = pd.DataFrame(support_audit)

print("\nEmpirical Residual Support Audit:")

print(
    support_audit.round(8).to_string(index=False)
)


# ============================================================
# 6. Generate common Monte Carlo draws
# ============================================================

rng = np.random.default_rng(RANDOM_SEED)

report_draws = {}

for report, group in definitions.groupby(
    "Report",
    sort=False,
):

    calibration_counts = group[
        "Calibration_Events"
    ].unique()

    if len(calibration_counts) != 1:

        raise ValueError(
            f"Inconsistent calibration count for {report}"
        )

    n_states = int(calibration_counts[0])

    report_draws[report] = rng.integers(
        low=0,
        high=n_states,
        size=N_SIMULATIONS,
    )


# ============================================================
# 7. Option portfolio repricing
# ============================================================

def reprice_positions(scenario_values, transmission):

    spy_return = scenario_values[:, OUTCOMES.index(
        "SPY_Daily_Return"
    )]

    vix_change = scenario_values[:, OUTCOMES.index(
        "VIX_Change_PP"
    )]

    # SPY returns are expressed in percentage units.

    S1 = S0 * (1 + spy_return / 100)

    raw_sigma1 = (
        SIGMA0
        + transmission * vix_change / 100
    )

    sigma1 = np.maximum(
        raw_sigma1,
        MIN_VOLATILITY,
    )

    volatility_floor_flag = (
        raw_sigma1 < MIN_VOLATILITY
    )

    spot_change = S1 - S0

    iv_change_pp = (
        sigma1 - SIGMA0
    ) * 100

    call1, put1 = black_scholes_prices(
        S1, K, T1, R, Q, sigma1
    )

    call_pnl = call1 - call0
    put_pnl = put1 - put0

    straddle_pnl = call_pnl + put_pnl

    # Static hedge established at the baseline option delta.

    hedge_pnl = -straddle_delta * spot_change

    hedged_straddle_pnl = (
        straddle_pnl + hedge_pnl
    )

    # Greek-based approximations.

    gamma_pnl = (
        0.5
        * greeks["Gamma"]
        * spot_change**2
    )

    vega_pnl = (
        greeks["Vega_Per_1PP"]
        * iv_change_pp
    )

    call_approx = (
        greeks["Call_Delta"] * spot_change
        + gamma_pnl
        + vega_pnl
        + greeks["Call_Theta_Per_Day"]
    )

    put_approx = (
        greeks["Put_Delta"] * spot_change
        + gamma_pnl
        + vega_pnl
        + greeks["Put_Theta_Per_Day"]
    )

    straddle_approx = call_approx + put_approx

    hedge_approx = straddle_approx + hedge_pnl

    exact = {
        "Long Call": call_pnl,
        "Long Put": put_pnl,
        "Long Straddle": straddle_pnl,
        "Delta-Hedged Straddle": hedged_straddle_pnl,
    }

    approximate = {
        "Long Call": call_approx,
        "Long Put": put_approx,
        "Long Straddle": straddle_approx,
        "Delta-Hedged Straddle": hedge_approx,
    }

    parity_error = np.max(
        np.abs(
            call1 - put1
            - (
                S1 * np.exp(-Q * T1)
                - K * np.exp(-R * T1)
            )
        )
    )

    return {
        "Exact": exact,
        "Approximate": approximate,
        "Spot": S1,
        "Volatility": sigma1,
        "Volatility_Floor_Flag": volatility_floor_flag,
        "Parity_Error": parity_error,
    }


# ============================================================
# 8. Risk measurement
# ============================================================

def calculate_tail_risk(pnl, confidence=0.95):

    pnl = np.asarray(pnl, dtype=float)

    losses = -pnl

    n = len(losses)

    sorted_losses = np.sort(losses)

    var_index = min(
        n - 1,
        int(np.ceil(confidence * n)) - 1,
    )

    var_loss = sorted_losses[var_index]

    # Fractional weighting calculates expected shortfall
    # over exactly the worst 5% probability mass.

    descending_losses = sorted_losses[::-1]

    tail_count = (1 - confidence) * n

    full_count = int(np.floor(tail_count))

    fraction = tail_count - full_count

    tail_sum = descending_losses[
        :full_count
    ].sum()

    if fraction > 0:

        tail_sum += (
            fraction
            * descending_losses[full_count]
        )

    expected_shortfall = tail_sum / tail_count

    return {
        "Expected_PnL": pnl.mean(),
        "PnL_Standard_Deviation": pnl.std(ddof=0),
        "Probability_Of_Loss_Pct": (
            np.mean(pnl < 0) * 100
        ),
        "VaR_95_Loss": var_loss,
        "Expected_Shortfall_95_Loss": expected_shortfall,
        "Minimum_PnL": pnl.min(),
        "Maximum_PnL": pnl.max(),
    }


# ============================================================
# 9. Estimate conditional risk
# ============================================================

risk_records = []
state_records = []
validation_records = []

for scenario in definitions.itertuples(index=False):

    print(
        f"\nRepricing scenario: "
        f"{scenario.Scenario}"
    )

    support = supports[
        scenario.Scenario_ID
    ].to_numpy(dtype=float)

    draws = report_draws[scenario.Report]

    for transmission in TRANSMISSION_FACTORS:

        repriced = reprice_positions(
            support,
            transmission,
        )

        validation_records.append({
            "Scenario_ID": scenario.Scenario_ID,
            "Volatility_Transmission": transmission,
            "Maximum_Parity_Error": (
                repriced["Parity_Error"]
            ),
            "Volatility_Floor_States": (
                repriced["Volatility_Floor_Flag"].sum()
            ),
            "Nonpositive_Spot_States": (
                repriced["Spot"] <= 0
            ).sum(),
        })

        for strategy in STRATEGIES:

            exact_pnl = repriced[
                "Exact"
            ][strategy]

            approximated_pnl = repriced[
                "Approximate"
            ][strategy]

            mc_pnl = exact_pnl[draws]

            exact_risk = calculate_tail_risk(
                exact_pnl
            )

            mc_risk = calculate_tail_risk(
                mc_pnl
            )

            approximation_error = np.abs(
                exact_pnl - approximated_pnl
            )

            mc_standard_error = (
                exact_risk["PnL_Standard_Deviation"]
                / np.sqrt(N_SIMULATIONS)
            )

            mean_difference = abs(
                mc_risk["Expected_PnL"]
                - exact_risk["Expected_PnL"]
            )

            risk_records.append({
                "Scenario_ID": scenario.Scenario_ID,
                "Report": scenario.Report,
                "Scenario": scenario.Scenario,
                "Strategy": strategy,
                "Volatility_Transmission": transmission,
                "Calibration_Events": len(support),
                "Simulations": N_SIMULATIONS,

                **exact_risk,

                "MC_Expected_PnL": (
                    mc_risk["Expected_PnL"]
                ),
                "MC_Probability_Of_Loss_Pct": (
                    mc_risk["Probability_Of_Loss_Pct"]
                ),
                "MC_VaR_95_Loss": (
                    mc_risk["VaR_95_Loss"]
                ),
                "MC_Expected_Shortfall_95_Loss": (
                    mc_risk["Expected_Shortfall_95_Loss"]
                ),
                "MC_Standard_Error": mc_standard_error,
                "MC_Mean_Absolute_Difference": (
                    mean_difference
                ),
                "MC_Mean_Validation_Passed": (
                    mean_difference
                    <= 5 * mc_standard_error + 1e-10
                ),
                "Greek_Approximation_MAE": (
                    approximation_error.mean()
                ),
                "Greek_Approximation_Max_Error": (
                    approximation_error.max()
                ),
            })

            for i in range(len(support)):

                state_records.append({
                    "Scenario_ID": scenario.Scenario_ID,
                    "Report": scenario.Report,
                    "Scenario": scenario.Scenario,
                    "Residual_State": i + 1,
                    "Volatility_Transmission": transmission,
                    "Strategy": strategy,
                    "Probability_Weight": 1 / len(support),
                    "Underlying_Price": repriced["Spot"][i],
                    "Implied_Volatility_Pct": (
                        repriced["Volatility"][i] * 100
                    ),
                    "Exact_PnL": exact_pnl[i],
                    "Greek_Approximation_PnL": (
                        approximated_pnl[i]
                    ),
                    "Absolute_Approximation_Error": (
                        approximation_error[i]
                    ),
                })


risk_summary = pd.DataFrame(risk_records)

state_results = pd.DataFrame(state_records)

validation = pd.DataFrame(validation_records)


# ============================================================
# 10. Volatility transmission comparison
# ============================================================

transmission_comparison = risk_summary.pivot(
    index=[
        "Report",
        "Scenario",
        "Strategy",
    ],
    columns="Volatility_Transmission",
    values="Expected_PnL",
).reset_index()

transmission_comparison.columns.name = None

transmission_comparison = transmission_comparison.rename(
    columns={
        0.0: "No_Volatility_Transmission",
        0.5: "Half_Volatility_Transmission",
        1.0: "Full_Volatility_Transmission",
    }
)

transmission_comparison[
    "Full_vs_No_Transmission_PnL"
] = (
    transmission_comparison[
        "Full_Volatility_Transmission"
    ]
    - transmission_comparison[
        "No_Volatility_Transmission"
    ]
)


# ============================================================
# 11. Greek approximation summary
# ============================================================

approximation_summary = (
    risk_summary
    .groupby(
        [
            "Strategy",
            "Volatility_Transmission",
        ],
        as_index=False,
    )
    .agg(
        Mean_Approximation_Error=(
            "Greek_Approximation_MAE",
            "mean",
        ),
        Maximum_Approximation_Error=(
            "Greek_Approximation_Max_Error",
            "max",
        ),
    )
)


# ============================================================
# 12. Final validation
# ============================================================

risk_value_columns = [
    "Expected_PnL",
    "PnL_Standard_Deviation",
    "Probability_Of_Loss_Pct",
    "VaR_95_Loss",
    "Expected_Shortfall_95_Loss",
    "MC_Expected_PnL",
]

nonfinite_values = (
    ~np.isfinite(
        risk_summary[
            risk_value_columns
        ].to_numpy()
    )
).sum()

es_violations = (
    risk_summary["Expected_Shortfall_95_Loss"]
    < risk_summary["VaR_95_Loss"] - 1e-10
).sum()

validation_summary = {
    "Economic_Scenarios": len(definitions),
    "Volatility_Transmission_Assumptions": (
        len(TRANSMISSION_FACTORS)
    ),
    "Option_Strategies": len(STRATEGIES),
    "Simulations_Per_Scenario": N_SIMULATIONS,
    "Risk_Summary_Observations": len(risk_summary),
    "Empirical_State_Observations": len(state_results),
    "Non_Finite_Risk_Values": int(nonfinite_values),
    "Expected_Shortfall_Violations": int(es_violations),
    "Monte_Carlo_Mean_Validation_Failures": int(
        (~risk_summary[
            "MC_Mean_Validation_Passed"
        ]).sum()
    ),
    "Maximum_Put_Call_Parity_Error": (
        validation["Maximum_Parity_Error"].max()
    ),
    "Maximum_Residual_Support_Error": (
        support_audit["Support_Error"].max()
    ),
    "Volatility_Floor_States": int(
        validation["Volatility_Floor_States"].sum()
    ),
    "Nonpositive_Spot_States": int(
        validation["Nonpositive_Spot_States"].sum()
    ),
    "Random_Seed": RANDOM_SEED,
}

expected_risk_rows = (
    len(definitions)
    * len(TRANSMISSION_FACTORS)
    * len(STRATEGIES)
)

assert len(risk_summary) == expected_risk_rows
assert nonfinite_values == 0
assert es_violations == 0

assert validation[
    "Maximum_Parity_Error"
].max() < 1e-8

assert validation[
    "Nonpositive_Spot_States"
].sum() == 0

assert risk_summary[
    "MC_Mean_Validation_Passed"
].all()

assert np.allclose(
    state_results.groupby(
        [
            "Scenario_ID",
            "Volatility_Transmission",
            "Strategy",
        ]
    )["Probability_Weight"].sum(),
    1.0,
)


# ============================================================
# 13. Display research results
# ============================================================

primary = risk_summary.loc[
    risk_summary["Volatility_Transmission"] == 1.0
]

print("\nExpected Option Portfolio PnL:")
print(
    primary.pivot(
        index=["Report", "Scenario"],
        columns="Strategy",
        values="Expected_PnL",
    ).round(4).to_string()
)

print("\nProbability of Option Portfolio Loss (%):")
print(
    primary.pivot(
        index=["Report", "Scenario"],
        columns="Strategy",
        values="Probability_Of_Loss_Pct",
    ).round(2).to_string()
)

print("\n95% Expected Shortfall Loss:")
print(
    primary.pivot(
        index=["Report", "Scenario"],
        columns="Strategy",
        values="Expected_Shortfall_95_Loss",
    ).round(4).to_string()
)

print("\nStraddle Volatility Transmission Sensitivity:")
print(
    transmission_comparison.loc[
        transmission_comparison["Strategy"].isin([
            "Long Straddle",
            "Delta-Hedged Straddle",
        ])
    ].round(4).to_string(index=False)
)

print("\nGreek Approximation Summary:")
print(
    approximation_summary
    .round(6)
    .to_string(index=False)
)

print("\nFinal Option Portfolio Validation:")

for key, value in validation_summary.items():

    print(f"{key}: {value}")


# ============================================================
# 14. Save datasets
# ============================================================

outputs = {
    "option_scenario_risk_summary.csv": risk_summary,
    "option_scenario_empirical_states.csv": state_results,
    "option_scenario_support_audit.csv": support_audit,
    "option_scenario_transmission_comparison.csv": (
        transmission_comparison
    ),
    "option_scenario_greek_approximation.csv": (
        approximation_summary
    ),
    "option_scenario_repricing_validation.csv": validation,
    "option_scenario_validation_summary.csv": (
        pd.DataFrame([validation_summary])
    ),
}

for filename, dataset in outputs.items():

    dataset.to_csv(
        PROCESSED / filename,
        index=False,
    )

print(f"\nDatasets Saved: {len(outputs)}")

print(
    "\nOption portfolio Monte Carlo "
    "and tail-risk analysis successfully completed."
)



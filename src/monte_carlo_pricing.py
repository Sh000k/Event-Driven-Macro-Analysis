from pathlib import Path
import math

import numpy as np
import pandas as pd


# ============================================================
# 1. CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"

INPUT_FILE = PROCESSED_DIR / "black_scholes_prices.csv"

RANDOM_SEED = 20261226

MAIN_SIMULATIONS = 100_000

SIMULATION_COUNTS = [1_000, 10_000, 100_000]

REPLICATIONS = 20

METHODS = ["Plain Monte Carlo", "Antithetic Variates"]

rng = np.random.default_rng(RANDOM_SEED)


# ============================================================
# 2. MONTE CARLO OPTION PRICING
# ============================================================

def monte_carlo_price(
    S, K, T, r, sigma, q,
    n_paths, method, generator
):

    if min(S, K) <= 0 or T < 0 or sigma < 0:

        raise ValueError("Invalid option inputs.")

    if n_paths < 4 or n_paths % 2 != 0:

        raise ValueError(
            "Use an even number of at least four paths."
        )

    if method == "Plain Monte Carlo":

        Z = generator.standard_normal(n_paths)

    elif method == "Antithetic Variates":

        half = generator.standard_normal(n_paths // 2)

        Z = np.concatenate([half, -half])

    else:

        raise ValueError("Unrecognised simulation method.")

    # Exact terminal distribution under risk-neutral GBM
    terminal_prices = S * np.exp(
        (r - q - 0.5 * sigma ** 2) * T
        + sigma * np.sqrt(T) * Z
    )

    discount_factor = np.exp(-r * T)

    call_payoffs = (
        discount_factor
        * np.maximum(terminal_prices - K, 0)
    )

    put_payoffs = (
        discount_factor
        * np.maximum(K - terminal_prices, 0)
    )

    results = []

    for option_type, payoffs in [
        ("Call", call_payoffs),
        ("Put", put_payoffs)
    ]:

        if method == "Antithetic Variates":

            # Individual antithetic draws are correlated.
            # Calculate standard errors from independent
            # pair averages rather than individual paths.

            independent_units = (
                payoffs[:n_paths // 2]
                + payoffs[n_paths // 2:]
            ) / 2

        else:

            independent_units = payoffs

        mc_price = independent_units.mean()

        standard_error = (
            independent_units.std(ddof=1)
            / np.sqrt(len(independent_units))
        )

        positive_units = np.count_nonzero(
            independent_units > 0
        )

        # Flag rare-payoff or degenerate simulations.
        ci_evaluable = (
            positive_units >= 30
            and standard_error > 1e-12
        )

        if ci_evaluable:

            ci_lower = mc_price - 1.96 * standard_error

            ci_upper = mc_price + 1.96 * standard_error

        else:

            ci_lower = np.nan

            ci_upper = np.nan

        results.append({
            "Option_Type": option_type,
            "Method": method,
            "Simulations": n_paths,
            "Independent_Units": len(independent_units),
            "Monte_Carlo_Price": mc_price,
            "Standard_Error": standard_error,
            "CI_Lower_95": ci_lower,
            "CI_Upper_95": ci_upper,
            "CI_Evaluable": ci_evaluable,
            "Positive_Payoff_Paths": int(
                np.count_nonzero(payoffs > 0)
            ),
            "Positive_Payoff_Pct": (
                np.mean(payoffs > 0) * 100
            )
        })

    # Verify the simulated put-call parity identity
    simulated_parity = (
        results[0]["Monte_Carlo_Price"]
        - results[1]["Monte_Carlo_Price"]
    )

    parity_reference = discount_factor * (
        terminal_prices.mean() - K
    )

    parity_error = abs(
        simulated_parity - parity_reference
    )

    for result in results:

        result["Simulated_Parity_Error"] = parity_error

        result["Mean_Terminal_Price"] = (
            terminal_prices.mean()
        )

        result["Expected_Terminal_Price"] = (
            S * np.exp((r - q) * T)
        )

    return results


# ============================================================
# 3. ANALYTICAL BENCHMARK COMPARISON
# ============================================================

def compare_with_benchmark(
    simulation_results,
    call_reference,
    put_reference
):

    output = []

    for result in simulation_results:

        benchmark = (
            call_reference
            if result["Option_Type"] == "Call"
            else put_reference
        )

        price = result["Monte_Carlo_Price"]

        error = price - benchmark

        result["Black_Scholes_Price"] = benchmark

        result["Pricing_Error"] = error

        result["Absolute_Error"] = abs(error)

        result["Squared_Error"] = error ** 2

        if result["CI_Evaluable"]:

            result["CI_Contains_Benchmark"] = float(
                result["CI_Lower_95"]
                <= benchmark
                <= result["CI_Upper_95"]
            )

        else:

            result["CI_Contains_Benchmark"] = np.nan

        output.append(result)

    return output


# ============================================================
# 4. LOAD ORIGINAL BLACK-SCHOLES DATASET
# ============================================================

options = pd.read_csv(INPUT_FILE)

print("\nOriginal Option Pricing Dataset Shape:")
print(options.shape)


# ============================================================
# 5. SIMULATE ALL OPTION SCENARIOS
# ============================================================

records = []

for scenario_id, row in options.iterrows():

    S = float(row["Spot_Price"])
    K = float(row["Strike_Price"])

    T = float(row["Time_To_Maturity_Years"])

    r = float(row["Risk_Free_Rate_Pct"]) / 100

    sigma = float(row["Volatility_Pct"]) / 100

    q = float(row["Dividend_Yield_Pct"]) / 100

    for method in METHODS:

        simulation = monte_carlo_price(
            S, K, T, r, sigma, q,
            MAIN_SIMULATIONS,
            method,
            rng
        )

        comparison = compare_with_benchmark(
            simulation,
            row["Call_Price"],
            row["Put_Price"]
        )

        for result in comparison:

            records.append({
                "Scenario_ID": scenario_id,
                "Spot_Price": S,
                "Strike_Price": K,
                "Maturity_Days": row["Maturity_Days"],
                "Volatility_Pct": sigma * 100,
                "Risk_Free_Rate_Pct": r * 100,
                "Dividend_Yield_Pct": q * 100,
                **result
            })

monte_carlo_results = pd.DataFrame(records)

print("\nMonte Carlo Pricing Dataset Shape:")
print(monte_carlo_results.shape)


# ============================================================
# 6. OVERALL PRICING PERFORMANCE
# ============================================================

pricing_summary = (
    monte_carlo_results
    .groupby(["Method", "Option_Type"])
    .agg(
        Observations=("Absolute_Error", "count"),

        Mean_Absolute_Error=(
            "Absolute_Error", "mean"
        ),

        Mean_Squared_Error=(
            "Squared_Error", "mean"
        ),

        Maximum_Absolute_Error=(
            "Absolute_Error", "max"
        ),

        Mean_Standard_Error=(
            "Standard_Error", "mean"
        ),

        Evaluable_Confidence_Intervals=(
            "CI_Evaluable", "sum"
        ),

        Zero_Payoff_Simulations=(
            "Positive_Payoff_Paths",
            lambda x: (x == 0).sum()
        ),

        CI_Coverage_Pct=(
            "CI_Contains_Benchmark",
            lambda x: x.mean() * 100
        )
    )
    .reset_index()
)

pricing_summary["RMSE"] = np.sqrt(
    pricing_summary["Mean_Squared_Error"]
)

print("\nMonte Carlo Pricing Performance:")

print(
    pricing_summary.round(6).to_string(index=False)
)


# ============================================================
# 7. BASELINE ATM OPTION COMPARISON
# ============================================================

baseline = monte_carlo_results.loc[
    (monte_carlo_results["Strike_Price"] == 100)
    & (monte_carlo_results["Maturity_Days"] == 30)
    & (monte_carlo_results["Volatility_Pct"] == 20)
].copy()

print("\nBaseline ATM Option Pricing:")

print(
    baseline[
        [
            "Option_Type",
            "Method",
            "Black_Scholes_Price",
            "Monte_Carlo_Price",
            "Absolute_Error",
            "Standard_Error",
            "CI_Lower_95",
            "CI_Upper_95"
        ]
    ].round(6).to_string(index=False)
)


# ============================================================
# 8. CONVERGENCE EXPERIMENT
# ============================================================

convergence_options = options.loc[
    (options["Strike_Price"] == 100)
    & (options["Volatility_Pct"] == 20)
    & (options["Maturity_Days"].isin([30, 365]))
].copy()

convergence_records = []

for _, row in convergence_options.iterrows():

    S = float(row["Spot_Price"])
    K = float(row["Strike_Price"])

    T = float(row["Time_To_Maturity_Years"])

    r = float(row["Risk_Free_Rate_Pct"]) / 100

    sigma = float(row["Volatility_Pct"]) / 100

    q = float(row["Dividend_Yield_Pct"]) / 100

    print(
        f"\nTesting convergence for "
        f"{row['Maturity_Days']}-day options..."
    )

    for n_paths in SIMULATION_COUNTS:

        for replication in range(1, REPLICATIONS + 1):

            for method in METHODS:

                simulation = monte_carlo_price(
                    S, K, T, r, sigma, q,
                    n_paths,
                    method,
                    rng
                )

                comparison = compare_with_benchmark(
                    simulation,
                    row["Call_Price"],
                    row["Put_Price"]
                )

                for result in comparison:

                    convergence_records.append({
                        "Maturity_Days":
                            row["Maturity_Days"],
                        "Replication": replication,
                        **result
                    })

convergence_results = pd.DataFrame(
    convergence_records
)

print("\nConvergence Dataset Shape:")
print(convergence_results.shape)


# ============================================================
# 9. CONVERGENCE SUMMARY
# ============================================================

convergence_summary = (
    convergence_results
    .groupby([
        "Maturity_Days",
        "Option_Type",
        "Method",
        "Simulations"
    ])
    .agg(
        Replications=("Replication", "count"),

        Mean_Monte_Carlo_Price=(
            "Monte_Carlo_Price", "mean"
        ),

        Black_Scholes_Price=(
            "Black_Scholes_Price", "first"
        ),

        Mean_Absolute_Error=(
            "Absolute_Error", "mean"
        ),

        Mean_Squared_Error=(
            "Squared_Error", "mean"
        ),

        Mean_Standard_Error=(
            "Standard_Error", "mean"
        ),

        Mean_Estimated_Variance=(
            "Standard_Error",
            lambda x: (x ** 2).mean()
        ),

        Empirical_Estimate_Std=(
            "Monte_Carlo_Price", "std"
        ),

        CI_Coverage_Pct=(
            "CI_Contains_Benchmark",
            lambda x: x.mean() * 100
        )
    )
    .reset_index()
)

convergence_summary["RMSE"] = np.sqrt(
    convergence_summary["Mean_Squared_Error"]
)

print("\nMonte Carlo Convergence Summary:")

print(
    convergence_summary[
        [
            "Maturity_Days",
            "Option_Type",
            "Method",
            "Simulations",
            "RMSE",
            "Mean_Standard_Error",
            "Empirical_Estimate_Std",
            "CI_Coverage_Pct"
        ]
    ].round(6).to_string(index=False)
)


# ============================================================
# 10. STANDARD ERROR SCALING
# ============================================================

scaling_records = []

for keys, group in convergence_summary.groupby(
    ["Maturity_Days", "Option_Type", "Method"]
):

    group = group.sort_values("Simulations")

    first = group.iloc[0]

    last = group.iloc[-1]

    expected_reduction = np.sqrt(
        last["Simulations"] / first["Simulations"]
    )

    observed_reduction = (
        first["Mean_Standard_Error"]
        / last["Mean_Standard_Error"]
    )

    scaling_records.append({
        "Maturity_Days": keys[0],
        "Option_Type": keys[1],
        "Method": keys[2],
        "Initial_Simulations": first["Simulations"],
        "Final_Simulations": last["Simulations"],
        "Expected_SE_Reduction_Factor":
            expected_reduction,
        "Observed_SE_Reduction_Factor":
            observed_reduction
    })

scaling_summary = pd.DataFrame(
    scaling_records
)

print("\nMonte Carlo Standard Error Scaling:")

print(
    scaling_summary.round(4).to_string(index=False)
)


# ============================================================
# 11. VARIANCE REDUCTION ANALYSIS
# ============================================================

variance_comparison = (
    convergence_summary.pivot(
        index=[
            "Maturity_Days",
            "Option_Type",
            "Simulations"
        ],
        columns="Method",
        values="Mean_Estimated_Variance"
    )
    .reset_index()
)

variance_comparison["Variance_Reduction_Pct"] = (
    1
    - variance_comparison["Antithetic Variates"]
    / variance_comparison["Plain Monte Carlo"]
) * 100

variance_comparison["Variance_Reduction_Factor"] = (
    variance_comparison["Plain Monte Carlo"]
    / variance_comparison["Antithetic Variates"]
)

print("\nAntithetic Variance Reduction:")

print(
    variance_comparison.round(6).to_string(index=False)
)


# ============================================================
# 12. DETERMINISTIC EDGE CASE TESTS
# ============================================================

edge_case_records = []

for method in METHODS:

    expiry = monte_carlo_price(
        S=100,
        K=95,
        T=0,
        r=0.04,
        sigma=0.20,
        q=0.015,
        n_paths=1000,
        method=method,
        generator=np.random.default_rng(100)
    )

    edge_case_records.append({
        "Method": method,
        "Test": "Expiry Payoff",
        "Passed": bool(
            abs(expiry[0]["Monte_Carlo_Price"] - 5)
            < 1e-10
            and abs(expiry[1]["Monte_Carlo_Price"])
            < 1e-10
        )
    })

    zero_vol = monte_carlo_price(
        S=100,
        K=100,
        T=1,
        r=0.04,
        sigma=0,
        q=0.015,
        n_paths=1000,
        method=method,
        generator=np.random.default_rng(100)
    )

    expected_call = (
        100 * np.exp(-0.015)
        - 100 * np.exp(-0.04)
    )

    edge_case_records.append({
        "Method": method,
        "Test": "Zero Volatility",
        "Passed": bool(
            abs(
                zero_vol[0]["Monte_Carlo_Price"]
                - expected_call
            ) < 1e-10
            and abs(
                zero_vol[1]["Monte_Carlo_Price"]
            ) < 1e-10
        )
    })

    repeat_1 = monte_carlo_price(
        100, 100, 30 / 365,
        0.04, 0.20, 0.015,
        1000, method,
        np.random.default_rng(123)
    )

    repeat_2 = monte_carlo_price(
        100, 100, 30 / 365,
        0.04, 0.20, 0.015,
        1000, method,
        np.random.default_rng(123)
    )

    edge_case_records.append({
        "Method": method,
        "Test": "Random Seed Reproducibility",
        "Passed": bool(
            repeat_1[0]["Monte_Carlo_Price"]
            == repeat_2[0]["Monte_Carlo_Price"]
            and repeat_1[1]["Monte_Carlo_Price"]
            == repeat_2[1]["Monte_Carlo_Price"]
        )
    })

edge_cases = pd.DataFrame(edge_case_records)

print("\nMonte Carlo Edge Case Tests:")

print(edge_cases.to_string(index=False))


# ============================================================
# 13. FINAL VALIDATION
# ============================================================

all_simulations = pd.concat(
    [
        monte_carlo_results,
        convergence_results
    ],
    ignore_index=True
)

validation = {
    "Original_Option_Scenarios": len(options),

    "Monte_Carlo_Pricing_Observations":
        len(monte_carlo_results),

    "Convergence_Observations":
        len(convergence_results),

    "Negative_Option_Prices": int(
        (
            all_simulations["Monte_Carlo_Price"]
            < -1e-10
        ).sum()
    ),

    "Non_Finite_Prices_Or_Standard_Errors": int(
        (~np.isfinite(
            all_simulations[
                [
                    "Monte_Carlo_Price",
                    "Standard_Error"
                ]
            ].to_numpy()
        )).sum()
    ),

    "Maximum_Simulated_Parity_Error": (
        all_simulations["Simulated_Parity_Error"].max()
    ),

    "Edge_Case_Tests_Passed": bool(
        edge_cases["Passed"].all()
    ),

    "Random_Seed": RANDOM_SEED
}

print("\nFinal Monte Carlo Validation:")

for key, value in validation.items():

    print(f"{key}: {value}")

if (
    validation["Negative_Option_Prices"] != 0
    or validation[
        "Non_Finite_Prices_Or_Standard_Errors"
    ] != 0
    or validation["Maximum_Simulated_Parity_Error"] > 1e-9
    or not validation["Edge_Case_Tests_Passed"]
):

    raise RuntimeError(
        "Monte Carlo validation failed."
    )


# ============================================================
# 14. SAVE DATASETS
# ============================================================

outputs = {
    "monte_carlo_option_prices.csv":
        monte_carlo_results,

    "monte_carlo_pricing_summary.csv":
        pricing_summary,

    "monte_carlo_baseline_comparison.csv":
        baseline,

    "monte_carlo_convergence_results.csv":
        convergence_results,

    "monte_carlo_convergence_summary.csv":
        convergence_summary,

    "monte_carlo_standard_error_scaling.csv":
        scaling_summary,

    "monte_carlo_variance_reduction.csv":
        variance_comparison,

    "monte_carlo_edge_case_tests.csv":
        edge_cases,

    "monte_carlo_validation.csv":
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
    "\nMonte Carlo pricing and convergence "
    "analysis successfully completed."
)


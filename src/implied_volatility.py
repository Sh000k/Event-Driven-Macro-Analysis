from pathlib import Path
import math

import numpy as np
import pandas as pd
from scipy.optimize import brentq


# ============================================================
# 1. PROJECT DIRECTORIES AND CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"

INPUT_FILE = PROCESSED_DIR / "black_scholes_prices.csv"

PRICE_TOLERANCE = 1e-10
IV_TOLERANCE = 1e-12
MAX_VOLATILITY = 5.0

# A one-percentage-point volatility change producing
# less than half a cent of price movement.
MIN_VEGA_PER_1PP = 0.005


# ============================================================
# 2. BLACK-SCHOLES PRICING FUNCTIONS
# ============================================================

def normal_cdf(x):

    return 0.5 * math.erfc(-x / math.sqrt(2))


def normal_pdf(x):

    return math.exp(-0.5 * x ** 2) / math.sqrt(
        2 * math.pi
    )


def black_scholes(S, K, T, r, sigma, q=0.0):

    if T == 0:

        return max(S - K, 0.0), max(K - S, 0.0)

    discounted_spot = S * math.exp(-q * T)
    discounted_strike = K * math.exp(-r * T)

    if sigma == 0:

        return (
            max(discounted_spot - discounted_strike, 0.0),
            max(discounted_strike - discounted_spot, 0.0)
        )

    d1 = (
        math.log(S / K)
        + (r - q + 0.5 * sigma ** 2) * T
    ) / (sigma * math.sqrt(T))

    d2 = d1 - sigma * math.sqrt(T)

    call_price = (
        discounted_spot * normal_cdf(d1)
        - discounted_strike * normal_cdf(d2)
    )

    put_price = (
        discounted_strike * normal_cdf(-d2)
        - discounted_spot * normal_cdf(-d1)
    )

    return call_price, put_price


def calculate_vega(S, K, T, r, sigma, q):

    if T <= 0 or sigma <= 0:

        return np.nan

    d1 = (
        math.log(S / K)
        + (r - q + 0.5 * sigma ** 2) * T
    ) / (sigma * math.sqrt(T))

    vega = (
        S
        * math.exp(-q * T)
        * normal_pdf(d1)
        * math.sqrt(T)
    )

    # Price change per one percentage point of volatility
    return vega / 100


# ============================================================
# 3. NO-ARBITRAGE PRICE BOUNDS
# ============================================================

def option_bounds(S, K, T, r, q, option_type):

    discounted_spot = S * math.exp(-q * T)
    discounted_strike = K * math.exp(-r * T)

    if option_type == "Call":

        return (
            max(discounted_spot - discounted_strike, 0.0),
            discounted_spot
        )

    if option_type == "Put":

        return (
            max(discounted_strike - discounted_spot, 0.0),
            discounted_strike
        )

    raise ValueError("Option type must be Call or Put.")


# ============================================================
# 4. BISECTION ROOT-FINDING
# ============================================================

def bisection(function, lower, upper):

    for iteration in range(1, 101):

        midpoint = (lower + upper) / 2

        value = function(midpoint)

        if value == 0 or upper - lower < IV_TOLERANCE:

            return midpoint, iteration

        if value > 0:

            upper = midpoint

        else:

            lower = midpoint

    raise RuntimeError("Bisection did not converge.")


# ============================================================
# 5. IMPLIED VOLATILITY SOLVER
# ============================================================

def solve_implied_volatility(
    price, S, K, T, r, q, option_type
):

    result = {
        "Solver_Status": "Not Estimated",
        "Lower_Bound": np.nan,
        "Upper_Bound": np.nan,
        "Brent_IV_Pct": np.nan,
        "Bisection_IV_Pct": np.nan,
        "Solver_Difference_PP": np.nan,
        "Brent_Function_Calls": np.nan,
        "Bisection_Iterations": np.nan,
        "Repriced_Option": np.nan,
        "Absolute_Repricing_Error": np.nan,
        "Vega_Per_1PP": np.nan,
        "Low_Vega_Flag": np.nan
    }

    inputs = [price, S, K, T, r, q]

    if (
        not all(math.isfinite(x) for x in inputs)
        or S <= 0
        or K <= 0
        or T < 0
        or price < 0
        or option_type not in ["Call", "Put"]
    ):

        result["Solver_Status"] = "Invalid Inputs"

        return result

    if T == 0:

        result["Solver_Status"] = "Expired Option"

        return result

    lower_bound, upper_bound = option_bounds(
        S, K, T, r, q, option_type
    )

    result["Lower_Bound"] = lower_bound
    result["Upper_Bound"] = upper_bound

    # Reject prices outside theoretical no-arbitrage bounds
    if price < lower_bound - PRICE_TOLERANCE:

        result["Solver_Status"] = "Below Lower Bound"

        return result

    if price > upper_bound + PRICE_TOLERANCE:

        result["Solver_Status"] = "Above Upper Bound"

        return result

    # Volatility cannot be recovered reliably at these limits
    if price <= lower_bound + PRICE_TOLERANCE:

        result["Solver_Status"] = "Near Lower Bound"

        return result

    if price >= upper_bound - PRICE_TOLERANCE:

        result["Solver_Status"] = "Near Upper Bound"

        return result

    # Use the out-of-the-money equivalent to reduce
    # numerical cancellation for deep ITM options.
    discounted_spot = S * math.exp(-q * T)
    discounted_strike = K * math.exp(-r * T)

    otm_index = (
        0 if discounted_spot <= discounted_strike else 1
    )

    target_time_value = price - lower_bound

    def objective(sigma):

        theoretical_prices = black_scholes(
            S, K, T, r, sigma, q
        )

        return (
            theoretical_prices[otm_index]
            - target_time_value
        )

    upper_value = objective(MAX_VOLATILITY)

    if upper_value < 0:

        result["Solver_Status"] = "Above Volatility Search Limit"

        return result

    if upper_value == 0:

        brent_iv = MAX_VOLATILITY
        brent_calls = 1

    else:

        brent_iv, brent_diagnostics = brentq(
            objective,
            0.0,
            MAX_VOLATILITY,
            xtol=IV_TOLERANCE,
            full_output=True
        )

        brent_calls = brent_diagnostics.function_calls

    bisection_iv, bisection_iterations = bisection(
        objective,
        0.0,
        MAX_VOLATILITY
    )

    call_price, put_price = black_scholes(
        S, K, T, r, brent_iv, q
    )

    repriced = (
        call_price if option_type == "Call" else put_price
    )

    vega = calculate_vega(
        S, K, T, r, brent_iv, q
    )

    result.update({
        "Solver_Status": "Solved",
        "Brent_IV_Pct": brent_iv * 100,
        "Bisection_IV_Pct": bisection_iv * 100,
        "Solver_Difference_PP": abs(
            brent_iv - bisection_iv
        ) * 100,
        "Brent_Function_Calls": brent_calls,
        "Bisection_Iterations": bisection_iterations,
        "Repriced_Option": repriced,
        "Absolute_Repricing_Error": abs(
            repriced - price
        ),
        "Vega_Per_1PP": vega,
        "Low_Vega_Flag": vega < MIN_VEGA_PER_1PP
    })

    return result


# ============================================================
# 6. LOAD PREVIOUS OPTION PRICING DATASET
# ============================================================

options = pd.read_csv(INPUT_FILE)

print("\nOriginal Option Pricing Dataset Shape:")
print(options.shape)

required_columns = [
    "Spot_Price",
    "Strike_Price",
    "Maturity_Days",
    "Time_To_Maturity_Years",
    "Risk_Free_Rate_Pct",
    "Dividend_Yield_Pct",
    "Volatility_Pct",
    "Call_Price",
    "Put_Price"
]

missing_columns = set(required_columns) - set(
    options.columns
)

if missing_columns:

    raise ValueError(
        f"Missing required columns: {missing_columns}"
    )


# ============================================================
# 7. RECOVER IMPLIED VOLATILITY
# ============================================================

records = []

for _, row in options.iterrows():

    S = float(row["Spot_Price"])
    K = float(row["Strike_Price"])
    T = float(row["Time_To_Maturity_Years"])
    r = float(row["Risk_Free_Rate_Pct"]) / 100
    q = float(row["Dividend_Yield_Pct"]) / 100

    true_volatility = float(row["Volatility_Pct"])

    for option_type, price_column in [
        ("Call", "Call_Price"),
        ("Put", "Put_Price")
    ]:

        exact_price = float(row[price_column])

        price_scenarios = {
            "Exact Theoretical Price": exact_price,
            "Rounded To Cent": round(exact_price, 2)
        }

        for price_source, input_price in (
            price_scenarios.items()
        ):

            result = solve_implied_volatility(
                input_price,
                S,
                K,
                T,
                r,
                q,
                option_type
            )

            recovered_iv = result["Brent_IV_Pct"]

            records.append({
                "Option_Type": option_type,
                "Price_Source": price_source,
                "Spot_Price": S,
                "Strike_Price": K,
                "Maturity_Days": row["Maturity_Days"],
                "Moneyness": S / K,
                "Original_Volatility_Pct": true_volatility,
                "Exact_Option_Price": exact_price,
                "Input_Option_Price": input_price,
                "Price_Rounding_Error": abs(
                    input_price - exact_price
                ),
                "IV_Recovery_Error_PP": abs(
                    recovered_iv - true_volatility
                ),
                **result
            })

results = pd.DataFrame(records)


# ============================================================
# 8. SAMPLE DEFINITIONS
# ============================================================

exact = results.loc[
    results["Price_Source"] == "Exact Theoretical Price"
].copy()

rounded = results.loc[
    results["Price_Source"] == "Rounded To Cent"
].copy()

exact_solved = exact.loc[
    exact["Solver_Status"] == "Solved"
].copy()

rounded_solved = rounded.loc[
    rounded["Solver_Status"] == "Solved"
].copy()

well_conditioned_exact = exact_solved.loc[
    exact_solved["Low_Vega_Flag"] == False
].copy()

all_solved = results.loc[
    results["Solver_Status"] == "Solved"
].copy()


# ============================================================
# 9. SOLVER STATUS SUMMARY
# ============================================================

status_summary = pd.crosstab(
    results["Solver_Status"],
    results["Price_Source"]
)

print("\nImplied Volatility Dataset Shape:")
print(results.shape)

print("\nSolver Status Summary:")
print(status_summary)


# ============================================================
# 10. RECOVERY ACCURACY
# ============================================================

summary_records = []

for sample_name, sample in [
    ("Exact Prices", exact),
    ("Rounded Prices", rounded)
]:

    solved = sample.loc[
        sample["Solver_Status"] == "Solved"
    ]

    summary_records.append({
        "Sample": sample_name,
        "Total_Options": len(sample),
        "Solved_Options": len(solved),
        "Solved_Pct": (
            len(solved) / len(sample) * 100
        ),
        "Low_Vega_Options": int(
            (solved["Low_Vega_Flag"] == True).sum()
        ),
        "Mean_IV_Error_PP": (
            solved["IV_Recovery_Error_PP"].mean()
        ),
        "Median_IV_Error_PP": (
            solved["IV_Recovery_Error_PP"].median()
        ),
        "Maximum_IV_Error_PP": (
            solved["IV_Recovery_Error_PP"].max()
        ),
        "Mean_Repricing_Error": (
            solved["Absolute_Repricing_Error"].mean()
        ),
        "Mean_Brent_Function_Calls": (
            solved["Brent_Function_Calls"].mean()
        ),
        "Mean_Bisection_Iterations": (
            solved["Bisection_Iterations"].mean()
        )
    })

recovery_summary = pd.DataFrame(summary_records)

print("\nImplied Volatility Recovery Summary:")
print(
    recovery_summary.round(8).to_string(index=False)
)


# ============================================================
# 11. BASELINE ATM VALIDATION
# ============================================================

baseline = results.loc[
    (results["Strike_Price"] == 100)
    & (results["Maturity_Days"] == 30)
    & (results["Original_Volatility_Pct"] == 20)
].copy()

print("\nBaseline ATM Implied Volatility:")

print(
    baseline[
        [
            "Option_Type",
            "Price_Source",
            "Input_Option_Price",
            "Original_Volatility_Pct",
            "Brent_IV_Pct",
            "Bisection_IV_Pct",
            "IV_Recovery_Error_PP",
            "Vega_Per_1PP"
        ]
    ].round(6).to_string(index=False)
)


# ============================================================
# 12. PRICE ROUNDING SENSITIVITY
# ============================================================

print("\nLargest Implied Volatility Errors After Rounding:")

print(
    rounded_solved.nlargest(
        10, "IV_Recovery_Error_PP"
    )[
        [
            "Option_Type",
            "Strike_Price",
            "Maturity_Days",
            "Original_Volatility_Pct",
            "Input_Option_Price",
            "Brent_IV_Pct",
            "IV_Recovery_Error_PP",
            "Vega_Per_1PP"
        ]
    ].round(6).to_string(index=False)
)

print("\nRounding Sensitivity by Vega Environment:")

vega_summary = (
    rounded_solved
    .groupby("Low_Vega_Flag")
    .agg(
        Options=("Brent_IV_Pct", "count"),
        Mean_IV_Error_PP=("IV_Recovery_Error_PP", "mean"),
        Median_IV_Error_PP=("IV_Recovery_Error_PP", "median"),
        Maximum_IV_Error_PP=("IV_Recovery_Error_PP", "max")
    )
    .reset_index()
)

print(
    vega_summary.round(6).to_string(index=False)
)


# ============================================================
# 13. INVALID PRICE AND BOUNDARY TESTS
# ============================================================

test_S = 100
test_K = 100
test_T = 30 / 365
test_r = 0.04
test_q = 0.015

lower, upper = option_bounds(
    test_S,
    test_K,
    test_T,
    test_r,
    test_q,
    "Call"
)

test_cases = [
    ("Below Lower Bound", lower / 2),
    ("Above Upper Bound", upper + 1),
    ("Near Lower Bound", lower),
    ("Near Upper Bound", upper),
    ("Invalid Inputs", -1.0)
]

test_records = []

for expected_status, test_price in test_cases:

    test_result = solve_implied_volatility(
        test_price,
        test_S,
        test_K,
        test_T,
        test_r,
        test_q,
        "Call"
    )

    test_records.append({
        "Test_Price": test_price,
        "Expected_Status": expected_status,
        "Actual_Status": test_result["Solver_Status"],
        "Passed": (
            expected_status
            == test_result["Solver_Status"]
        )
    })

boundary_tests = pd.DataFrame(test_records)

print("\nBoundary and Invalid Price Tests:")
print(
    boundary_tests.round(6).to_string(index=False)
)


# ============================================================
# 14. FINAL VALIDATION GATE
# ============================================================

if well_conditioned_exact.empty:

    raise RuntimeError(
        "No well-conditioned exact prices were solved."
    )

max_iv_error = (
    well_conditioned_exact["IV_Recovery_Error_PP"].max()
)

max_solver_difference = (
    well_conditioned_exact["Solver_Difference_PP"].max()
)

max_repricing_error = (
    all_solved["Absolute_Repricing_Error"].max()
)

non_finite_solutions = int(
    (
        ~np.isfinite(
            all_solved[
                [
                    "Brent_IV_Pct",
                    "Bisection_IV_Pct",
                    "Absolute_Repricing_Error"
                ]
            ].to_numpy()
        )
    ).sum()
)

validation = {
    "Exact_Price_Options": len(exact),
    "Rounded_Price_Options": len(rounded),

    "Well_Conditioned_Exact_Options":
        len(well_conditioned_exact),

    "Maximum_Well_Conditioned_IV_Error_PP":
        max_iv_error,

    "Maximum_Solver_Difference_PP":
        max_solver_difference,

    "Maximum_Repricing_Error":
        max_repricing_error,

    "Non_Finite_Solutions":
        non_finite_solutions,

    "Boundary_Tests_Passed":
        bool(boundary_tests["Passed"].all())
}

print("\nFinal Validation Summary:")

for key, value in validation.items():

    print(f"{key}: {value}")

if (
    max_iv_error > 1e-4
    or max_solver_difference > 1e-4
    or max_repricing_error > 1e-8
    or non_finite_solutions != 0
    or not boundary_tests["Passed"].all()
):

    raise RuntimeError(
        "Implied volatility validation failed."
    )


# ============================================================
# 15. SAVE DATASETS
# ============================================================

results.to_csv(
    PROCESSED_DIR / "implied_volatility_results.csv",
    index=False
)

recovery_summary.to_csv(
    PROCESSED_DIR / "implied_volatility_summary.csv",
    index=False
)

status_summary.to_csv(
    PROCESSED_DIR / "implied_volatility_solver_status.csv"
)

vega_summary.to_csv(
    PROCESSED_DIR / "implied_volatility_rounding_sensitivity.csv",
    index=False
)

boundary_tests.to_csv(
    PROCESSED_DIR / "implied_volatility_boundary_tests.csv",
    index=False
)

pd.DataFrame([validation]).to_csv(
    PROCESSED_DIR / "implied_volatility_validation.csv",
    index=False
)

print(
    "\nImplied volatility analysis successfully completed."
)



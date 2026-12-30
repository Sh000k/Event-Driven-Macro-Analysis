from pathlib import Path
from itertools import product
import math

import numpy as np
import pandas as pd


# ============================================================
# 1. PROJECT DIRECTORIES
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"

PROCESSED_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# 2. MODEL PARAMETERS
# ============================================================

SPOT_PRICE = 100.0

RISK_FREE_RATE = 0.04
DIVIDEND_YIELD = 0.015

STRIKE_PRICES = [80, 90, 95, 100, 105, 110, 120]

MATURITY_DAYS = [7, 30, 60, 90, 180, 365]

VOLATILITIES = [0.10, 0.20, 0.30, 0.50]

TOLERANCE = 1e-9


# ============================================================
# 3. STANDARD NORMAL CDF
# ============================================================

def normal_cdf(x):

    return 0.5 * math.erfc(-x / math.sqrt(2))


# ============================================================
# 4. BLACK-SCHOLES-MERTON PRICING FUNCTION
# ============================================================

def black_scholes(S, K, T, r, sigma, q=0.0):

    inputs = [S, K, T, r, sigma, q]

    if not all(math.isfinite(x) for x in inputs):
        raise ValueError("All inputs must be finite.")

    if S <= 0 or K <= 0:
        raise ValueError("Spot and strike must be positive.")

    if T < 0 or sigma < 0:
        raise ValueError(
            "Maturity and volatility cannot be negative."
        )

    # Option at expiration
    if T == 0:

        call_price = max(S - K, 0.0)
        put_price = max(K - S, 0.0)

        return call_price, put_price

    discounted_spot = S * math.exp(-q * T)
    discounted_strike = K * math.exp(-r * T)

    # Deterministic underlying when volatility is zero
    if sigma == 0:

        call_price = max(
            discounted_spot - discounted_strike,
            0.0
        )

        put_price = max(
            discounted_strike - discounted_spot,
            0.0
        )

        return call_price, put_price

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


# ============================================================
# 5. KNOWN ANALYTICAL BENCHMARK
# ============================================================

benchmark_call, benchmark_put = black_scholes(
    S=100,
    K=100,
    T=1,
    r=0.05,
    sigma=0.20,
    q=0.0
)

expected_call = 10.450583572185565
expected_put = 5.573526022256971

benchmark_results = pd.DataFrame([
    {
        "Option_Type": "Call",
        "Calculated_Price": benchmark_call,
        "Reference_Price": expected_call,
        "Absolute_Error": abs(
            benchmark_call - expected_call
        )
    },
    {
        "Option_Type": "Put",
        "Calculated_Price": benchmark_put,
        "Reference_Price": expected_put,
        "Absolute_Error": abs(
            benchmark_put - expected_put
        )
    }
])

benchmark_results["Passed"] = (
    benchmark_results["Absolute_Error"] < TOLERANCE
)


# ============================================================
# 6. GENERATE THEORETICAL OPTION PRICES
# ============================================================

records = []

for K, days, sigma in product(
    STRIKE_PRICES,
    MATURITY_DAYS,
    VOLATILITIES
):

    T = days / 365

    call_price, put_price = black_scholes(
        S=SPOT_PRICE,
        K=K,
        T=T,
        r=RISK_FREE_RATE,
        sigma=sigma,
        q=DIVIDEND_YIELD
    )

    discounted_spot = (
        SPOT_PRICE * math.exp(-DIVIDEND_YIELD * T)
    )

    discounted_strike = (
        K * math.exp(-RISK_FREE_RATE * T)
    )

    # Put-call parity
    parity_lhs = call_price - put_price

    parity_rhs = (
        discounted_spot - discounted_strike
    )

    parity_error = abs(parity_lhs - parity_rhs)

    # No-arbitrage bounds
    call_lower_bound = max(
        discounted_spot - discounted_strike,
        0.0
    )

    call_upper_bound = discounted_spot

    put_lower_bound = max(
        discounted_strike - discounted_spot,
        0.0
    )

    put_upper_bound = discounted_strike

    call_bounds_passed = (
        call_lower_bound - TOLERANCE
        <= call_price
        <= call_upper_bound + TOLERANCE
    )

    put_bounds_passed = (
        put_lower_bound - TOLERANCE
        <= put_price
        <= put_upper_bound + TOLERANCE
    )

    records.append({
        "Spot_Price": SPOT_PRICE,
        "Strike_Price": K,
        "Maturity_Days": days,
        "Time_To_Maturity_Years": T,
        "Risk_Free_Rate_Pct": RISK_FREE_RATE * 100,
        "Dividend_Yield_Pct": DIVIDEND_YIELD * 100,
        "Volatility_Pct": sigma * 100,
        "Moneyness": SPOT_PRICE / K,
        "Call_Price": call_price,
        "Put_Price": put_price,
        "Call_Intrinsic_Value": max(SPOT_PRICE - K, 0),
        "Put_Intrinsic_Value": max(K - SPOT_PRICE, 0),
        "Call_Lower_Bound": call_lower_bound,
        "Call_Upper_Bound": call_upper_bound,
        "Put_Lower_Bound": put_lower_bound,
        "Put_Upper_Bound": put_upper_bound,
        "Put_Call_Parity_Error": parity_error,
        "Call_Bounds_Passed": call_bounds_passed,
        "Put_Bounds_Passed": put_bounds_passed
    })

options = pd.DataFrame(records)


# ============================================================
# 7. STRIKE SENSITIVITY VALIDATION
# ============================================================

call_strike_violations = 0
put_strike_violations = 0

for _, group in options.groupby(
    ["Maturity_Days", "Volatility_Pct"]
):

    group = group.sort_values("Strike_Price")

    call_changes = np.diff(
        group["Call_Price"].to_numpy()
    )

    put_changes = np.diff(
        group["Put_Price"].to_numpy()
    )

    # Calls should decrease as strike increases
    call_strike_violations += int(
        (call_changes > TOLERANCE).sum()
    )

    # Puts should increase as strike increases
    put_strike_violations += int(
        (put_changes < -TOLERANCE).sum()
    )


# ============================================================
# 8. VOLATILITY SENSITIVITY VALIDATION
# ============================================================

call_volatility_violations = 0
put_volatility_violations = 0

for _, group in options.groupby(
    ["Strike_Price", "Maturity_Days"]
):

    group = group.sort_values("Volatility_Pct")

    call_changes = np.diff(
        group["Call_Price"].to_numpy()
    )

    put_changes = np.diff(
        group["Put_Price"].to_numpy()
    )

    # Both option prices should increase with volatility
    call_volatility_violations += int(
        (call_changes < -TOLERANCE).sum()
    )

    put_volatility_violations += int(
        (put_changes < -TOLERANCE).sum()
    )


# ============================================================
# 9. EDGE CASE VALIDATION
# ============================================================

expiry_call, expiry_put = black_scholes(
    S=100,
    K=95,
    T=0,
    r=0.04,
    sigma=0.20
)

zero_vol_call, zero_vol_put = black_scholes(
    S=100,
    K=100,
    T=1,
    r=0.04,
    sigma=0,
    q=0.015
)

zero_vol_expected = (
    100 * math.exp(-0.015)
    - 100 * math.exp(-0.04)
)

expiry_passed = (
    abs(expiry_call - 5.0) < TOLERANCE
    and abs(expiry_put) < TOLERANCE
)

zero_volatility_passed = (
    abs(zero_vol_call - zero_vol_expected) < TOLERANCE
    and abs(zero_vol_put) < TOLERANCE
)


# ============================================================
# 10. VALIDATION SUMMARY
# ============================================================

validation = {
    "Total_Option_Scenarios": len(options),

    "Individual_Option_Prices": len(options) * 2,

    "Missing_Prices": int(
        options[["Call_Price", "Put_Price"]]
        .isna()
        .sum()
        .sum()
    ),

    "Non_Finite_Prices": int(
        (
            ~np.isfinite(
                options[["Call_Price", "Put_Price"]]
                .to_numpy()
            )
        ).sum()
    ),

    "Negative_Prices": int(
        (
            options[["Call_Price", "Put_Price"]]
            < -TOLERANCE
        ).sum().sum()
    ),

    "Put_Call_Parity_Violations": int(
        (
            options["Put_Call_Parity_Error"]
            > TOLERANCE
        ).sum()
    ),

    "Maximum_Parity_Error": float(
        options["Put_Call_Parity_Error"].max()
    ),

    "Call_Bound_Violations": int(
        (~options["Call_Bounds_Passed"]).sum()
    ),

    "Put_Bound_Violations": int(
        (~options["Put_Bounds_Passed"]).sum()
    ),

    "Call_Strike_Violations":
        call_strike_violations,

    "Put_Strike_Violations":
        put_strike_violations,

    "Call_Volatility_Violations":
        call_volatility_violations,

    "Put_Volatility_Violations":
        put_volatility_violations,

    "Analytical_Benchmark_Passed": bool(
        benchmark_results["Passed"].all()
    ),

    "Expiry_Test_Passed": expiry_passed,

    "Zero_Volatility_Test_Passed":
        zero_volatility_passed
}


# ============================================================
# 11. BASELINE OPTION SCENARIO
# ============================================================

baseline = options.loc[
    (options["Strike_Price"] == 100)
    & (options["Maturity_Days"] == 30)
    & (options["Volatility_Pct"] == 20)
].copy()


# ============================================================
# 12. SENSITIVITY TABLES
# ============================================================

strike_sensitivity = options.loc[
    (options["Maturity_Days"] == 30)
    & (options["Volatility_Pct"] == 20),
    ["Strike_Price", "Call_Price", "Put_Price"]
]

volatility_sensitivity = options.loc[
    (options["Strike_Price"] == 100)
    & (options["Maturity_Days"] == 30),
    ["Volatility_Pct", "Call_Price", "Put_Price"]
]

maturity_sensitivity = options.loc[
    (options["Strike_Price"] == 100)
    & (options["Volatility_Pct"] == 20),
    ["Maturity_Days", "Call_Price", "Put_Price"]
]


# ============================================================
# 13. PRINT DIAGNOSTICS
# ============================================================

print("\nBlack-Scholes Analytical Benchmark:")
print(
    benchmark_results.round(10).to_string(index=False)
)

print("\nOption Pricing Dataset Shape:")
print(options.shape)

print("\nValidation Summary:")

for key, value in validation.items():
    print(f"{key}: {value}")

print("\nBaseline 30-Day At-The-Money Option:")
print(
    baseline[
        [
            "Spot_Price",
            "Strike_Price",
            "Maturity_Days",
            "Volatility_Pct",
            "Call_Price",
            "Put_Price"
        ]
    ].round(4).to_string(index=False)
)

print("\nStrike Price Sensitivity:")
print(
    strike_sensitivity.round(4).to_string(index=False)
)

print("\nVolatility Sensitivity:")
print(
    volatility_sensitivity.round(4).to_string(index=False)
)

print("\nMaturity Sensitivity:")
print(
    maturity_sensitivity.round(4).to_string(index=False)
)


# ============================================================
# 14. FINAL VALIDATION GATE
# ============================================================

failure_metrics = [
    "Missing_Prices",
    "Non_Finite_Prices",
    "Negative_Prices",
    "Put_Call_Parity_Violations",
    "Call_Bound_Violations",
    "Put_Bound_Violations",
    "Call_Strike_Violations",
    "Put_Strike_Violations",
    "Call_Volatility_Violations",
    "Put_Volatility_Violations"
]

failed_metrics = [
    key for key in failure_metrics
    if validation[key] != 0
]

required_tests = [
    "Analytical_Benchmark_Passed",
    "Expiry_Test_Passed",
    "Zero_Volatility_Test_Passed"
]

failed_metrics.extend([
    key for key in required_tests
    if not validation[key]
])

if failed_metrics:

    raise RuntimeError(
        f"Option pricing validation failed: {failed_metrics}"
    )


# ============================================================
# 15. SAVE RESULTS
# ============================================================

options.to_csv(
    PROCESSED_DIR / "black_scholes_prices.csv",
    index=False
)

benchmark_results.to_csv(
    PROCESSED_DIR / "black_scholes_benchmark.csv",
    index=False
)

pd.DataFrame([validation]).to_csv(
    PROCESSED_DIR / "black_scholes_validation.csv",
    index=False
)

strike_sensitivity.to_csv(
    PROCESSED_DIR / "option_strike_sensitivity.csv",
    index=False
)

volatility_sensitivity.to_csv(
    PROCESSED_DIR / "option_volatility_sensitivity.csv",
    index=False
)

maturity_sensitivity.to_csv(
    PROCESSED_DIR / "option_maturity_sensitivity.csv",
    index=False
)

print(
    "\nBlack-Scholes option pricing successfully completed."
)
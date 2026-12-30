
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd

from scipy.linalg import solve_banded
from scipy.special import ndtr


# ============================================================
# 1. Configuration
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

PROCESSED = ROOT / "data" / "processed"

R = 0.04
Q = 0.015

S_MAX = 400.0

PRODUCTION_SPACE_STEPS = 800

METHODS = [
    "Backward Euler",
    "Crank-Nicolson",
]

PRICE_ERROR_TOLERANCE = 0.02


# ============================================================
# 2. Load original option scenarios
# ============================================================

source = PROCESSED / "black_scholes_prices.csv"

df = pd.read_csv(source)

required_columns = [
    "Spot_Price",
    "Strike_Price",
    "Maturity_Days",
    "Volatility_Pct",
    "Call_Price",
    "Put_Price",
]

missing = [
    column
    for column in required_columns
    if column not in df.columns
]

if missing:

    raise ValueError(
        f"Missing option dataset columns: {missing}"
    )

print("Original Option Pricing Dataset Shape:")
print(df.shape)


# ============================================================
# 3. Analytical Black-Scholes benchmark
# ============================================================

def black_scholes(S, K, T, r, q, sigma):

    if T == 0:

        return (
            max(S - K, 0),
            max(K - S, 0),
        )

    if sigma == 0:

        discounted_spot = S * np.exp(-q * T)

        discounted_strike = K * np.exp(-r * T)

        return (
            max(discounted_spot - discounted_strike, 0),
            max(discounted_strike - discounted_spot, 0),
        )

    d1 = (
        np.log(S / K)
        + (r - q + 0.5 * sigma**2) * T
    ) / (sigma * np.sqrt(T))

    d2 = d1 - sigma * np.sqrt(T)

    call = (
        S * np.exp(-q * T) * ndtr(d1)
        - K * np.exp(-r * T) * ndtr(d2)
    )

    put = (
        K * np.exp(-r * T) * ndtr(-d2)
        - S * np.exp(-q * T) * ndtr(-d1)
    )

    return float(call), float(put)


# Reconcile analytical prices with the original dataset.

benchmark_errors = []

for row in df.itertuples(index=False):

    call, put = black_scholes(
        row.Spot_Price,
        row.Strike_Price,
        row.Maturity_Days / 365,
        R,
        Q,
        row.Volatility_Pct / 100,
    )

    benchmark_errors.extend([
        abs(call - row.Call_Price),
        abs(put - row.Put_Price),
    ])


maximum_benchmark_error = max(benchmark_errors)

print("\nMaximum Original Analytical Price Error:")
print(maximum_benchmark_error)

if maximum_benchmark_error > 1e-6:

    raise ValueError(
        "Original analytical prices do not match "
        "the current parameter assumptions."
    )


# ============================================================
# 4. Boundary conditions
# ============================================================

def option_boundaries(S_max, K, tau, r, q):

    # Value at S = 0.

    lower = np.array([
        0.0,
        K * np.exp(-r * tau),
    ])

    # Approximate value at a sufficiently large S.

    upper = np.array([
        S_max * np.exp(-q * tau)
        - K * np.exp(-r * tau),
        0.0,
    ])

    return lower, upper


# ============================================================
# 5. Finite difference PDE solver
# ============================================================

def finite_difference_prices(
    S0,
    K,
    T,
    r,
    q,
    sigma,
    space_steps=800,
    time_steps=100,
    method="Crank-Nicolson",
    S_max=400,
):

    if S0 <= 0 or K <= 0 or T < 0 or sigma < 0:

        raise ValueError("Invalid option inputs.")

    if S_max <= max(S0, K):

        raise ValueError("Upper boundary is too small.")

    if space_steps < 3 or time_steps < 1:

        raise ValueError("Invalid numerical grid.")

    if method not in METHODS:

        raise ValueError(f"Unknown method: {method}")

    # Expiry and zero-volatility analytical limits.

    if T == 0 or sigma == 0:

        call, put = black_scholes(
            S0, K, T, r, q, sigma
        )

        return call, put, 0.0

    M = int(space_steps)
    N = int(time_steps)

    dS = S_max / M
    dt = T / N

    S = np.linspace(0, S_max, M + 1)

    # Columns represent call and put values.

    V = np.column_stack([
        np.maximum(S - K, 0),
        np.maximum(K - S, 0),
    ])

    i = np.arange(1, M, dtype=float)

    # Coefficients of the spatial PDE operator.

    a = 0.5 * (
        sigma**2 * i**2
        - (r - q) * i
    )

    b = -(
        sigma**2 * i**2 + r
    )

    c = 0.5 * (
        sigma**2 * i**2
        + (r - q) * i
    )

    matrix_cache = {}

    def time_step(V_old, tau_new, step_size, theta):

        cache_key = (step_size, theta)

        if cache_key not in matrix_cache:

            # Compact representation of the
            # tridiagonal implicit matrix.

            ab = np.zeros((3, M - 1))

            ab[0, 1:] = (
                -theta * step_size * c[:-1]
            )

            ab[1, :] = (
                1 - theta * step_size * b
            )

            ab[2, :-1] = (
                -theta * step_size * a[1:]
            )

            matrix_cache[cache_key] = ab

        ab = matrix_cache[cache_key]

        explicit_weight = (
            (1 - theta) * step_size
        )

        rhs = (
            V_old[1:-1]
            + explicit_weight * (
                a[:, None] * V_old[:-2]
                + b[:, None] * V_old[1:-1]
                + c[:, None] * V_old[2:]
            )
        )

        lower, upper = option_boundaries(
            S_max,
            K,
            tau_new,
            r,
            q,
        )

        rhs[0] += (
            theta * step_size * a[0] * lower
        )

        rhs[-1] += (
            theta * step_size * c[-1] * upper
        )

        interior = solve_banded(
            (1, 1),
            ab,
            rhs,
            check_finite=False,
        )

        V_new = np.empty_like(V_old)

        V_new[0] = lower
        V_new[-1] = upper
        V_new[1:-1] = interior

        return V_new

    if method == "Backward Euler":

        for j in range(N):

            V = time_step(
                V,
                (j + 1) * dt,
                dt,
                theta=1.0,
            )

    else:

        # Rannacher smoothing:
        # replace the first Crank-Nicolson step
        # with two half-sized implicit steps.

        V = time_step(
            V,
            dt / 2,
            dt / 2,
            theta=1.0,
        )

        V = time_step(
            V,
            dt,
            dt / 2,
            theta=1.0,
        )

        for j in range(1, N):

            V = time_step(
                V,
                (j + 1) * dt,
                dt,
                theta=0.5,
            )

    call = np.interp(
        S0, S, V[:, 0]
    )

    put = np.interp(
        S0, S, V[:, 1]
    )

    # Check positivity across the final numerical grid.

    minimum_grid_value = float(np.min(V))

    return (
        float(call),
        float(put),
        minimum_grid_value,
    )


# ============================================================
# 6. Evaluate all original option scenarios
# ============================================================

pricing_records = []

for method in METHODS:

    print(f"\nEstimating {method} prices...")

    for row in df.itertuples(index=False):

        S0 = float(row.Spot_Price)
        K = float(row.Strike_Price)

        T = row.Maturity_Days / 365

        sigma = row.Volatility_Pct / 100

        time_steps = max(
            100,
            int(2 * row.Maturity_Days),
        )

        start = perf_counter()

        call, put, minimum_grid_value = (
            finite_difference_prices(
                S0,
                K,
                T,
                R,
                Q,
                sigma,
                space_steps=PRODUCTION_SPACE_STEPS,
                time_steps=time_steps,
                method=method,
                S_max=S_MAX,
            )
        )

        elapsed = perf_counter() - start

        analytical_call, analytical_put = (
            black_scholes(
                S0, K, T, R, Q, sigma
            )
        )

        parity_error = abs(
            call - put
            - (
                S0 * np.exp(-Q * T)
                - K * np.exp(-R * T)
            )
        )

        for option_type, numerical, analytical in [
            ("Call", call, analytical_call),
            ("Put", put, analytical_put),
        ]:

            pricing_records.append({
                "Method": method,
                "Option_Type": option_type,
                "Spot_Price": S0,
                "Strike_Price": K,
                "Maturity_Days": row.Maturity_Days,
                "Volatility_Pct": row.Volatility_Pct,
                "Space_Steps": PRODUCTION_SPACE_STEPS,
                "Time_Steps": time_steps,
                "Underlying_Grid_Step": (
                    S_MAX / PRODUCTION_SPACE_STEPS
                ),
                "Black_Scholes_Price": analytical,
                "PDE_Price": numerical,
                "Signed_Error": numerical - analytical,
                "Absolute_Error": abs(
                    numerical - analytical
                ),
                "Squared_Error": (
                    numerical - analytical
                )**2,
                "Put_Call_Parity_Error": parity_error,
                "Minimum_Grid_Value": minimum_grid_value,
                "Joint_Solver_Runtime_Seconds": elapsed,
            })


pricing = pd.DataFrame(pricing_records)

performance = (
    pricing
    .groupby(
        ["Method", "Option_Type"],
        as_index=False,
    )
    .agg(
        Observations=("PDE_Price", "count"),
        Mean_Absolute_Error=("Absolute_Error", "mean"),
        Maximum_Absolute_Error=("Absolute_Error", "max"),
        Mean_Squared_Error=("Squared_Error", "mean"),
        Maximum_Parity_Error=(
            "Put_Call_Parity_Error", "max"
        ),
        Mean_Joint_Solver_Runtime_Seconds=(
            "Joint_Solver_Runtime_Seconds", "mean"
        ),
    )
)

performance["RMSE"] = np.sqrt(
    performance["Mean_Squared_Error"]
)


# ============================================================
# 7. Spatial convergence
# ============================================================

spatial_records = []

for maturity in [30, 365]:

    print(
        f"\nTesting spatial convergence "
        f"for {maturity}-day options..."
    )

    T = maturity / 365

    reference = black_scholes(
        100, 100, T, R, Q, 0.20
    )

    for M in [100, 200, 400, 800]:

        numerical = finite_difference_prices(
            100,
            100,
            T,
            R,
            Q,
            0.20,
            space_steps=M,
            time_steps=800,
            method="Crank-Nicolson",
            S_max=S_MAX,
        )

        for j, option_type in enumerate(
            ["Call", "Put"]
        ):

            spatial_records.append({
                "Method": "Crank-Nicolson",
                "Maturity_Days": maturity,
                "Option_Type": option_type,
                "Space_Steps": M,
                "Time_Steps": 800,
                "Grid_Step": S_MAX / M,
                "Analytical_Price": reference[j],
                "PDE_Price": numerical[j],
                "Absolute_Error": abs(
                    numerical[j] - reference[j]
                ),
            })


spatial = pd.DataFrame(spatial_records)

spatial["Previous_Error"] = (
    spatial
    .groupby([
        "Maturity_Days",
        "Option_Type",
    ])["Absolute_Error"]
    .shift(1)
)

with np.errstate(divide="ignore", invalid="ignore"):

    spatial["Observed_Order"] = np.log2(
        spatial["Previous_Error"]
        / spatial["Absolute_Error"]
    )


# ============================================================
# 8. Temporal convergence
# ============================================================

temporal_records = []

print("\nTesting temporal convergence...")

# Keep spatial grid fixed to isolate time-stepping error.

reference = finite_difference_prices(
    100,
    100,
    1.0,
    R,
    Q,
    0.20,
    space_steps=800,
    time_steps=1600,
    method="Crank-Nicolson",
    S_max=S_MAX,
)

for method in METHODS:

    for N in [25, 50, 100, 200, 400]:

        numerical = finite_difference_prices(
            100,
            100,
            1.0,
            R,
            Q,
            0.20,
            space_steps=800,
            time_steps=N,
            method=method,
            S_max=S_MAX,
        )

        for j, option_type in enumerate(
            ["Call", "Put"]
        ):

            temporal_records.append({
                "Method": method,
                "Option_Type": option_type,
                "Space_Steps": 800,
                "Time_Steps": N,
                "Reference_Time_Steps": 1600,
                "Numerical_Reference_Price": reference[j],
                "PDE_Price": numerical[j],
                "Absolute_Error": abs(
                    numerical[j] - reference[j]
                ),
            })


temporal = pd.DataFrame(temporal_records)

temporal["Previous_Error"] = (
    temporal
    .groupby([
        "Method",
        "Option_Type",
    ])["Absolute_Error"]
    .shift(1)
)

with np.errstate(divide="ignore", invalid="ignore"):

    temporal["Observed_Order"] = np.log2(
        temporal["Previous_Error"]
        / temporal["Absolute_Error"]
    )


# ============================================================
# 9. Boundary sensitivity
# ============================================================

boundary_records = []

for maturity, volatility in [
    (7, 10),
    (30, 20),
    (365, 50),
]:

    T = maturity / 365

    sigma = volatility / 100

    small_domain = finite_difference_prices(
        100,
        100,
        T,
        R,
        Q,
        sigma,
        space_steps=800,
        time_steps=800,
        S_max=400,
    )

    large_domain = finite_difference_prices(
        100,
        100,
        T,
        R,
        Q,
        sigma,
        space_steps=1200,
        time_steps=800,
        S_max=600,
    )

    # Both grids have the same underlying spacing: 0.5.

    for j, option_type in enumerate(
        ["Call", "Put"]
    ):

        boundary_records.append({
            "Option_Type": option_type,
            "Maturity_Days": maturity,
            "Volatility_Pct": volatility,
            "Price_SMax_400": small_domain[j],
            "Price_SMax_600": large_domain[j],
            "Absolute_Boundary_Difference": abs(
                small_domain[j] - large_domain[j]
            ),
        })


boundary = pd.DataFrame(boundary_records)


# ============================================================
# 10. Edge case validation
# ============================================================

edge_records = []

for method in METHODS:

    # Expiry tests.

    for S0 in [80, 100, 120]:

        call, put, _ = finite_difference_prices(
            S0, 100, 0, R, Q, 0.20,
            method=method,
        )

        expected_call = max(S0 - 100, 0)

        expected_put = max(100 - S0, 0)

        edge_records.append({
            "Method": method,
            "Test": f"Expiry Payoff S={S0}",
            "Passed": (
                np.isclose(call, expected_call)
                and np.isclose(put, expected_put)
            ),
        })

    # Deterministic zero-volatility limit.

    call, put, _ = finite_difference_prices(
        100, 100, 30 / 365, R, Q, 0,
        method=method,
    )

    expected_call = max(
        100 * np.exp(-Q * 30 / 365)
        - 100 * np.exp(-R * 30 / 365),
        0,
    )

    expected_put = max(
        100 * np.exp(-R * 30 / 365)
        - 100 * np.exp(-Q * 30 / 365),
        0,
    )

    edge_records.append({
        "Method": method,
        "Test": "Zero Volatility Analytical Limit",
        "Passed": (
            np.isclose(call, expected_call)
            and np.isclose(put, expected_put)
        ),
    })


edge_tests = pd.DataFrame(edge_records)


# ============================================================
# 11. Final pricing validation
# ============================================================

nonfinite_prices = (
    ~np.isfinite(pricing["PDE_Price"])
).sum()

negative_prices = (
    pricing["PDE_Price"] < -1e-10
).sum()

negative_grid_values = (
    pricing["Minimum_Grid_Value"] < -1e-8
).sum()

accuracy_violations = (
    pricing["Absolute_Error"]
    > PRICE_ERROR_TOLERANCE
).sum()

# Test numerical no-arbitrage price bounds.

T = pricing["Maturity_Days"] / 365

discounted_spot = (
    pricing["Spot_Price"] * np.exp(-Q * T)
)

discounted_strike = (
    pricing["Strike_Price"] * np.exp(-R * T)
)

is_call = pricing["Option_Type"] == "Call"

lower_bound = np.where(
    is_call,
    np.maximum(
        discounted_spot - discounted_strike,
        0,
    ),
    np.maximum(
        discounted_strike - discounted_spot,
        0,
    ),
)

upper_bound = np.where(
    is_call,
    discounted_spot,
    discounted_strike,
)

bound_violations = (
    (
        pricing["PDE_Price"]
        < lower_bound - PRICE_ERROR_TOLERANCE
    )
    |
    (
        pricing["PDE_Price"]
        > upper_bound + PRICE_ERROR_TOLERANCE
    )
).sum()

validation_summary = {
    "Original_Option_Scenarios": len(df),
    "Numerical_Methods": len(METHODS),
    "PDE_Pricing_Observations": len(pricing),
    "Spatial_Convergence_Observations": len(spatial),
    "Temporal_Convergence_Observations": len(temporal),
    "Boundary_Sensitivity_Observations": len(boundary),
    "Non_Finite_Prices": int(nonfinite_prices),
    "Negative_Prices": int(negative_prices),
    "Negative_Grid_Value_Observations": int(
        negative_grid_values
    ),
    "Price_Bound_Violations": int(bound_violations),
    "Pricing_Accuracy_Tolerance": PRICE_ERROR_TOLERANCE,
    "Pricing_Accuracy_Violations": int(
        accuracy_violations
    ),
    "Maximum_Absolute_Pricing_Error": (
        pricing["Absolute_Error"].max()
    ),
    "Maximum_PDE_Parity_Error": (
        pricing["Put_Call_Parity_Error"].max()
    ),
    "Maximum_Boundary_Sensitivity": (
        boundary["Absolute_Boundary_Difference"].max()
    ),
    "Edge_Case_Tests_Passed": bool(
        edge_tests["Passed"].all()
    ),
}

assert len(pricing) == len(df) * len(METHODS) * 2


# ============================================================
# 12. Display results
# ============================================================

print("\nFinite Difference Pricing Dataset Shape:")
print(pricing.shape)

print("\nPDE Pricing Performance:")
print(performance.round(8).to_string(index=False))

baseline = pricing.loc[
    (pricing["Spot_Price"] == 100)
    & (pricing["Strike_Price"] == 100)
    & (pricing["Maturity_Days"] == 30)
    & (pricing["Volatility_Pct"] == 20),
    [
        "Method",
        "Option_Type",
        "Black_Scholes_Price",
        "PDE_Price",
        "Absolute_Error",
    ],
]

print("\nBaseline 30-Day ATM Option Prices:")
print(baseline.round(8).to_string(index=False))

print("\nSpatial Convergence:")
print(spatial.round(8).to_string(index=False))

print("\nTemporal Convergence:")
print(temporal.round(8).to_string(index=False))

print("\nUpper Boundary Sensitivity:")
print(boundary.round(10).to_string(index=False))

print("\nEdge Case Tests:")
print(edge_tests.to_string(index=False))

print("\nFinal PDE Validation:")

for key, value in validation_summary.items():

    print(f"{key}: {value}")


# ============================================================
# 13. Save datasets
# ============================================================

outputs = {
    "pde_option_prices.csv": pricing,
    "pde_pricing_performance.csv": performance,
    "pde_spatial_convergence.csv": spatial,
    "pde_temporal_convergence.csv": temporal,
    "pde_boundary_sensitivity.csv": boundary,
    "pde_edge_case_tests.csv": edge_tests,
    "pde_validation_summary.csv": (
        pd.DataFrame([validation_summary])
    ),
}

for filename, dataset in outputs.items():

    dataset.to_csv(
        PROCESSED / filename,
        index=False,
    )

print(f"\nDatasets Saved: {len(outputs)}")

if (
    nonfinite_prices
    or negative_prices
    or negative_grid_values
    or accuracy_violations
    or bound_violations
    or not edge_tests["Passed"].all()
):

    print(
        "\nWARNING: Numerical validation requires review."
    )

else:

    print(
        "\nFinite difference option pricing "
        "successfully completed."
    )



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

INPUT_FILE = PROCESSED_DIR / "black_scholes_prices.csv"


# ============================================================
# 2. NORMAL DISTRIBUTION FUNCTIONS
# ============================================================

def normal_cdf(x):

    return 0.5 * math.erfc(-x / math.sqrt(2))


def normal_pdf(x):

    return math.exp(-0.5 * x ** 2) / math.sqrt(
        2 * math.pi
    )


# ============================================================
# 3. BLACK-SCHOLES PRICING
# ============================================================

def black_scholes(S, K, T, r, sigma, q=0.0):

    if T == 0:

        return max(S - K, 0), max(K - S, 0)

    discounted_spot = S * math.exp(-q * T)
    discounted_strike = K * math.exp(-r * T)

    if sigma == 0:

        return (
            max(discounted_spot - discounted_strike, 0),
            max(discounted_strike - discounted_spot, 0)
        )

    d1 = (
        math.log(S / K)
        + (r - q + 0.5 * sigma ** 2) * T
    ) / (sigma * math.sqrt(T))

    d2 = d1 - sigma * math.sqrt(T)

    call = (
        discounted_spot * normal_cdf(d1)
        - discounted_strike * normal_cdf(d2)
    )

    put = (
        discounted_strike * normal_cdf(-d2)
        - discounted_spot * normal_cdf(-d1)
    )

    return call, put


# ============================================================
# 4. ANALYTICAL OPTION GREEKS
# ============================================================

def analytical_greeks(S, K, T, r, sigma, q, option_type):

    if T <= 0 or sigma <= 0:

        raise ValueError(
            "Analytical Greeks require positive maturity "
            "and volatility."
        )

    d1 = (
        math.log(S / K)
        + (r - q + 0.5 * sigma ** 2) * T
    ) / (sigma * math.sqrt(T))

    d2 = d1 - sigma * math.sqrt(T)

    dividend_discount = math.exp(-q * T)
    discounted_spot = S * dividend_discount
    discounted_strike = K * math.exp(-r * T)

    pdf_d1 = normal_pdf(d1)

    # Gamma: identical for European calls and puts
    gamma = (
        dividend_discount * pdf_d1
        / (S * sigma * math.sqrt(T))
    )

    # Vega per one percentage point of volatility
    vega = (
        discounted_spot
        * pdf_d1
        * math.sqrt(T)
    ) / 100

    common_theta = (
        -discounted_spot
        * pdf_d1
        * sigma
        / (2 * math.sqrt(T))
    )

    if option_type == "Call":

        delta = dividend_discount * normal_cdf(d1)

        theta = (
            common_theta
            - r * discounted_strike * normal_cdf(d2)
            + q * discounted_spot * normal_cdf(d1)
        ) / 365

        rho = (
            T * discounted_strike * normal_cdf(d2)
        ) / 100

    elif option_type == "Put":

        delta = -dividend_discount * normal_cdf(-d1)

        theta = (
            common_theta
            + r * discounted_strike * normal_cdf(-d2)
            - q * discounted_spot * normal_cdf(-d1)
        ) / 365

        rho = (
            -T * discounted_strike * normal_cdf(-d2)
        ) / 100

    else:

        raise ValueError("Option type must be Call or Put.")

    return {
        "Delta": delta,
        "Gamma": gamma,
        "Vega_Per_1PP": vega,
        "Theta_Per_Day": theta,
        "Rho_Per_1PP": rho
    }


# ============================================================
# 5. NUMERICAL GREEKS USING CENTRAL FINITE DIFFERENCES
# ============================================================

def numerical_greeks(S, K, T, r, sigma, q, option_type):

    option_index = 0 if option_type == "Call" else 1

    h_S = S * 1e-4
    h_vol = min(1e-4, sigma / 10)
    h_T = min(1e-5, T / 10)
    h_r = 1e-5

    def price(
        spot=S,
        maturity=T,
        rate=r,
        volatility=sigma
    ):

        return black_scholes(
            spot,
            K,
            maturity,
            rate,
            volatility,
            q
        )[option_index]

    base_price = price()

    price_up = price(spot=S + h_S)
    price_down = price(spot=S - h_S)

    delta = (
        price_up - price_down
    ) / (2 * h_S)

    gamma = (
        price_up - 2 * base_price + price_down
    ) / h_S ** 2

    vega = (
        price(volatility=sigma + h_vol)
        - price(volatility=sigma - h_vol)
    ) / (2 * h_vol * 100)

    # Negative derivative with respect to time to maturity
    theta = -(
        price(maturity=T + h_T)
        - price(maturity=T - h_T)
    ) / (2 * h_T * 365)

    rho = (
        price(rate=r + h_r)
        - price(rate=r - h_r)
    ) / (2 * h_r * 100)

    return {
        "Delta": delta,
        "Gamma": gamma,
        "Vega_Per_1PP": vega,
        "Theta_Per_Day": theta,
        "Rho_Per_1PP": rho
    }


# ============================================================
# 6. LOAD AND PROCESS OPTION SCENARIOS
# ============================================================

options = pd.read_csv(INPUT_FILE)

print("\nOriginal Option Dataset Shape:")
print(options.shape)

greek_names = [
    "Delta",
    "Gamma",
    "Vega_Per_1PP",
    "Theta_Per_Day",
    "Rho_Per_1PP"
]

records = []
identity_records = []

for scenario_id, row in options.iterrows():

    S = float(row["Spot_Price"])
    K = float(row["Strike_Price"])
    T = float(row["Time_To_Maturity_Years"])

    r = float(row["Risk_Free_Rate_Pct"]) / 100
    q = float(row["Dividend_Yield_Pct"]) / 100
    sigma = float(row["Volatility_Pct"]) / 100

    if (
        not all(math.isfinite(x) for x in [S, K, T, r, q, sigma])
        or min(S, K, T, sigma) <= 0
    ):

        raise ValueError(
            f"Invalid inputs in scenario {scenario_id}"
        )

    prices = black_scholes(S, K, T, r, sigma, q)

    scenario_greeks = {}

    for option_type, model_price, price_column in [
        ("Call", prices[0], "Call_Price"),
        ("Put", prices[1], "Put_Price")
    ]:

        analytical = analytical_greeks(
            S, K, T, r, sigma, q, option_type
        )

        numerical = numerical_greeks(
            S, K, T, r, sigma, q, option_type
        )

        scenario_greeks[option_type] = analytical

        record = {
            "Scenario_ID": scenario_id,
            "Option_Type": option_type,
            "Spot_Price": S,
            "Strike_Price": K,
            "Maturity_Days": row["Maturity_Days"],
            "Time_To_Maturity_Years": T,
            "Volatility_Pct": sigma * 100,
            "Risk_Free_Rate_Pct": r * 100,
            "Dividend_Yield_Pct": q * 100,
            "Moneyness": S / K,
            "Option_Price": model_price,
            "Price_Reconciliation_Error": abs(
                model_price - row[price_column]
            )
        }

        for greek in greek_names:

            record[greek] = analytical[greek]

            record[f"Numerical_{greek}"] = (
                numerical[greek]
            )

            record[f"Absolute_Error_{greek}"] = abs(
                analytical[greek] - numerical[greek]
            )

        records.append(record)

    # Greek identities derived from put-call parity
    call = scenario_greeks["Call"]
    put = scenario_greeks["Put"]

    discounted_spot = S * math.exp(-q * T)
    discounted_strike = K * math.exp(-r * T)

    identity_records.append({
        "Scenario_ID": scenario_id,

        "Delta_Parity_Error": abs(
            call["Delta"]
            - put["Delta"]
            - math.exp(-q * T)
        ),

        "Gamma_Equality_Error": abs(
            call["Gamma"] - put["Gamma"]
        ),

        "Vega_Equality_Error": abs(
            call["Vega_Per_1PP"] - put["Vega_Per_1PP"]
        ),

        "Theta_Parity_Error": abs(
            call["Theta_Per_Day"]
            - put["Theta_Per_Day"]
            - (
                q * discounted_spot
                - r * discounted_strike
            ) / 365
        ),

        "Rho_Parity_Error": abs(
            call["Rho_Per_1PP"]
            - put["Rho_Per_1PP"]
            - T * discounted_strike / 100
        )
    })

greeks = pd.DataFrame(records)
identities = pd.DataFrame(identity_records)

print("\nOption Greeks Dataset Shape:")
print(greeks.shape)


# ============================================================
# 7. ANALYTICAL VERSUS NUMERICAL VALIDATION
# ============================================================

tolerances = {
    "Delta": 2e-5,
    "Gamma": 1e-5,
    "Vega_Per_1PP": 1e-6,
    "Theta_Per_Day": 1e-6,
    "Rho_Per_1PP": 1e-6
}

validation_records = []

for greek in greek_names:

    errors = greeks[f"Absolute_Error_{greek}"]

    validation_records.append({
        "Greek": greek,
        "Observations": len(errors),
        "Mean_Absolute_Error": errors.mean(),
        "Maximum_Absolute_Error": errors.max(),
        "Tolerance": tolerances[greek],
        "Violations": int(
            (
                (errors > tolerances[greek])
                | ~np.isfinite(errors)
            ).sum()
        )
    })

validation = pd.DataFrame(validation_records)

print("\nAnalytical vs Numerical Greek Validation:")
print(validation.to_string(index=False))


# ============================================================
# 8. ECONOMIC AND NO-ARBITRAGE VALIDATION
# ============================================================

calls = greeks.loc[
    greeks["Option_Type"] == "Call"
]

puts = greeks.loc[
    greeks["Option_Type"] == "Put"
]

dividend_discount = np.exp(
    -greeks["Dividend_Yield_Pct"] / 100
    * greeks["Time_To_Maturity_Years"]
)

call_discount = dividend_discount.loc[calls.index]
put_discount = dividend_discount.loc[puts.index]

tolerance = 1e-10

economic_validation = {
    "Negative_Call_Delta": int(
        (calls["Delta"] < -tolerance).sum()
    ),

    "Call_Delta_Upper_Bound_Violations": int(
        (calls["Delta"] > call_discount + tolerance).sum()
    ),

    "Positive_Put_Delta": int(
        (puts["Delta"] > tolerance).sum()
    ),

    "Put_Delta_Lower_Bound_Violations": int(
        (puts["Delta"] < -put_discount - tolerance).sum()
    ),

    "Negative_Gamma": int(
        (greeks["Gamma"] < -tolerance).sum()
    ),

    "Negative_Vega": int(
        (greeks["Vega_Per_1PP"] < -tolerance).sum()
    ),

    "Negative_Call_Rho": int(
        (calls["Rho_Per_1PP"] < -tolerance).sum()
    ),

    "Positive_Put_Rho": int(
        (puts["Rho_Per_1PP"] > tolerance).sum()
    )
}

print("\nGreek Economic Validation:")

for key, value in economic_validation.items():

    print(f"{key}: {value}")

identity_maxima = identities.drop(
    columns="Scenario_ID"
).max()

print("\nMaximum Greek Parity Identity Errors:")
print(identity_maxima.to_string())

max_price_error = greeks[
    "Price_Reconciliation_Error"
].max()

non_finite = int(
    (~np.isfinite(
        greeks[
            greek_names
            + [f"Numerical_{g}" for g in greek_names]
        ].to_numpy()
    )).sum()
)

print("\nMaximum Price Reconciliation Error:")
print(max_price_error)

print("\nNon-Finite Greeks:")
print(non_finite)


# ============================================================
# 9. BASELINE ATM OPTION GREEKS
# ============================================================

baseline = greeks.loc[
    np.isclose(greeks["Strike_Price"], 100)
    & np.isclose(greeks["Spot_Price"], 100)
    & np.isclose(greeks["Maturity_Days"], 30)
    & np.isclose(greeks["Volatility_Pct"], 20)
].copy()

if len(baseline) != 2:

    raise ValueError(
        "Expected one baseline call and one baseline put."
    )

print("\nBaseline 30-Day ATM Option Greeks:")

print(
    baseline[
        ["Option_Type", "Option_Price"] + greek_names
    ].round(6).to_string(index=False)
)


# ============================================================
# 10. STRIKE AND MATURITY SENSITIVITY
# ============================================================

strike_sensitivity = greeks.loc[
    (greeks["Maturity_Days"] == 30)
    & np.isclose(greeks["Volatility_Pct"], 20)
].copy()

maturity_sensitivity = greeks.loc[
    np.isclose(greeks["Strike_Price"], 100)
    & np.isclose(greeks["Volatility_Pct"], 20)
].copy()

print("\nStrike Sensitivity — 30-Day Options:")

print(
    strike_sensitivity[
        ["Option_Type", "Strike_Price"] + greek_names
    ].round(6).to_string(index=False)
)

print("\nMaturity Sensitivity — ATM Options:")

print(
    maturity_sensitivity[
        ["Option_Type", "Maturity_Days"] + greek_names
    ].round(6).to_string(index=False)
)


# ============================================================
# 11. HYPOTHETICAL MACROECONOMIC SHOCK SCENARIOS
# ============================================================

SPOT_SHOCKS = [-5, -2, 0, 2, 5]

VOLATILITY_SHOCKS = [-5, 0, 5]

RATE_SHOCKS_BPS = [-25, 0, 25]

ELAPSED_DAYS = 1

scenario_records = []

for _, row in baseline.iterrows():

    S = row["Spot_Price"]
    K = row["Strike_Price"]
    T = row["Time_To_Maturity_Years"]

    r = row["Risk_Free_Rate_Pct"] / 100
    q = row["Dividend_Yield_Pct"] / 100
    sigma = row["Volatility_Pct"] / 100

    option_type = row["Option_Type"]

    original_price = row["Option_Price"]

    option_index = 0 if option_type == "Call" else 1

    for spot_shock, vol_shock, rate_shock in product(
        SPOT_SHOCKS,
        VOLATILITY_SHOCKS,
        RATE_SHOCKS_BPS
    ):

        spot_change = S * spot_shock / 100

        new_spot = S + spot_change

        new_volatility = sigma + vol_shock / 100

        new_rate = r + rate_shock / 10000

        new_maturity = T - ELAPSED_DAYS / 365

        # Full nonlinear repricing
        scenario_price = black_scholes(
            new_spot,
            K,
            new_maturity,
            new_rate,
            new_volatility,
            q
        )[option_index]

        exact_pnl = scenario_price - original_price

        # Greek-based P&L decomposition
        delta_pnl = (
            row["Delta"] * spot_change
        )

        gamma_pnl = (
            0.5 * row["Gamma"] * spot_change ** 2
        )

        vega_pnl = (
            row["Vega_Per_1PP"] * vol_shock
        )

        theta_pnl = (
            row["Theta_Per_Day"] * ELAPSED_DAYS
        )

        rho_pnl = (
            row["Rho_Per_1PP"] * rate_shock / 100
        )

        combined_pnl = (
            delta_pnl
            + gamma_pnl
            + vega_pnl
            + theta_pnl
            + rho_pnl
        )

        scenario_records.append({
            "Option_Type": option_type,
            "Spot_Shock_Pct": spot_shock,
            "Volatility_Shock_PP": vol_shock,
            "Rate_Shock_BPS": rate_shock,
            "Elapsed_Calendar_Days": ELAPSED_DAYS,
            "Initial_Option_Price": original_price,
            "Scenario_Option_Price": scenario_price,
            "Exact_PnL": exact_pnl,
            "Delta_PnL": delta_pnl,
            "Gamma_PnL": gamma_pnl,
            "Vega_PnL": vega_pnl,
            "Theta_PnL": theta_pnl,
            "Rho_PnL": rho_pnl,
            "Combined_Greeks_PnL": combined_pnl,
            "Delta_Only_Absolute_Error": abs(
                exact_pnl - delta_pnl
            ),
            "Combined_Greeks_Absolute_Error": abs(
                exact_pnl - combined_pnl
            )
        })

scenarios = pd.DataFrame(scenario_records)


# ============================================================
# 12. P&L APPROXIMATION DIAGNOSTICS
# ============================================================

scenario_summary = (
    scenarios.groupby("Option_Type")
    .agg(
        Scenarios=("Exact_PnL", "count"),

        Mean_Delta_Only_Error=(
            "Delta_Only_Absolute_Error", "mean"
        ),

        Mean_Combined_Greeks_Error=(
            "Combined_Greeks_Absolute_Error", "mean"
        ),

        Maximum_Combined_Greeks_Error=(
            "Combined_Greeks_Absolute_Error", "max"
        )
    )
    .reset_index()
)

scenario_summary["Approximation_Error_Reduction_Pct"] = (
    (
        scenario_summary["Mean_Delta_Only_Error"]
        - scenario_summary["Mean_Combined_Greeks_Error"]
    )
    / scenario_summary["Mean_Delta_Only_Error"]
    * 100
)

print("\nHypothetical Shock Scenario Dataset Shape:")
print(scenarios.shape)

selected_scenarios = scenarios.loc[
    (scenarios["Rate_Shock_BPS"] == 0)
    & (
        (
            (scenarios["Spot_Shock_Pct"] == -2)
            & (scenarios["Volatility_Shock_PP"] == 5)
        )
        | (
            (scenarios["Spot_Shock_Pct"] == 0)
            & (scenarios["Volatility_Shock_PP"] == 0)
        )
        | (
            (scenarios["Spot_Shock_Pct"] == 2)
            & (scenarios["Volatility_Shock_PP"] == -5)
        )
    )
]

print("\nSelected Market Shock Scenarios:")

print(
    selected_scenarios[
        [
            "Option_Type",
            "Spot_Shock_Pct",
            "Volatility_Shock_PP",
            "Exact_PnL",
            "Delta_PnL",
            "Gamma_PnL",
            "Vega_PnL",
            "Theta_PnL",
            "Combined_Greeks_PnL",
            "Combined_Greeks_Absolute_Error"
        ]
    ].round(6).to_string(index=False)
)

print("\nScenario Approximation Summary:")
print(
    scenario_summary.round(6).to_string(index=False)
)


# ============================================================
# 13. FINAL VALIDATION GATE
# ============================================================

passed = (
    validation["Violations"].sum() == 0
    and sum(economic_validation.values()) == 0
    and identity_maxima.max() < 1e-9
    and max_price_error < 1e-9
    and non_finite == 0
    and len(greeks) == len(options) * 2
    and len(scenarios) == 90
)

print("\nAll Greek Validation Checks Passed:")
print(passed)

if not passed:

    raise RuntimeError(
        "Option Greek validation failed."
    )


# ============================================================
# 14. SAVE DATASETS
# ============================================================

outputs = {
    "option_greeks.csv": greeks,
    "option_greeks_validation.csv": validation,
    "option_greeks_parity_validation.csv": identities,
    "option_greeks_economic_validation.csv":
        pd.DataFrame([economic_validation]),
    "option_greeks_baseline.csv": baseline,
    "option_greeks_strike_sensitivity.csv":
        strike_sensitivity,
    "option_greeks_maturity_sensitivity.csv":
        maturity_sensitivity,
    "option_shock_scenarios.csv": scenarios,
    "option_shock_summary.csv": scenario_summary
}

for filename, dataframe in outputs.items():

    dataframe.to_csv(
        PROCESSED_DIR / filename,
        index=False
    )

print("\nDatasets Saved:")
print(len(outputs))

print(
    "\nOption Greeks and sensitivity analysis "
    "successfully completed."
)



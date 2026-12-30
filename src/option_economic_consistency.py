"""Milestone 6C.2B: SPXW forward calibration and quote consistency.

Uses only the existing cleaned Cboe snapshot; no data downloads or changes to
upstream files. Estimates the discount factor and forward jointly from matched
call/put midpoints using spread-scaled robust least squares. Bid/ask interval
feasibility and local strike checks are diagnostics, not tradeable arbitrage
claims. Standard 16:00 New York PM expiry is assumed (verify special sessions).
"""
from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import least_squares, linprog


ROOT = Path(__file__).resolve().parent.parent
EPS = 1e-6                 # index points: numerical tolerance, not liquidity allowance
MIN_PAIRS = 10
MIN_SPREAD_SCALE = 0.05    # index points, caps the influence of tiny spreads
TIGHT_SPREAD_PCT = 10.0
RATE_REVIEW_LOW_PCT = -5.0
RATE_REVIEW_HIGH_PCT = 20.0   # illustrative review bounds, NOT market rates
KEY = ["Snapshot_ID", "Expiration_Date"]
INPUTS = [
    "option_chain_candidates.csv",
    "option_chain_matched_pairs.csv",
    "option_chain_metadata.csv",
    "option_chain_maturity_selection.csv",
]


def sha256(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def require_columns(df, names, label):
    missing = set(names) - set(df.columns)
    if missing:
        raise ValueError(f"{label}: missing columns {sorted(missing)}")


def flags(series, label):
    """Parse bools explicitly; bool('False') would be True."""
    values = series.astype(str).str.strip().str.lower()
    mapped = values.map({"true": True, "false": False, "1": True, "0": False})
    if mapped.isna().any():
        raise ValueError(f"{label}: unrecognised boolean")
    return mapped.astype(bool)


def dates(series):
    return pd.to_datetime(series, errors="raise").dt.normalize()


def floats(df, cols, label):
    for col in cols:
        df[col] = pd.to_numeric(df[col], errors="raise")
        if not np.isfinite(df[col]).all():
            raise ValueError(f"{label}: non-finite {col}")


def read_inputs(folder):
    c, p, m, s = [pd.read_csv(folder / name) for name in INPUTS]
    require_columns(c, KEY + [
        "Strike_Price", "Contract_Symbol", "Contract_Root", "Option_Type",
        "Bid", "Ask", "Mid_Price", "Relative_Spread_Pct", "Spot_Price",
        "Days_To_Expiration", "Snapshot_Timestamp_UTC", "Candidate_Quote",
        "Quote_Freshness_Verified",
    ], "candidates")
    require_columns(p, KEY + [
        "Strike_Price", "Bid_Call", "Ask_Call", "Mid_Price_Call",
        "Relative_Spread_Pct_Call", "Bid_Put", "Ask_Put", "Mid_Price_Put",
        "Relative_Spread_Pct_Put", "Days_To_Expiration", "Spot_Price",
        "Call_Minus_Put", "Parity_Interval_Lower", "Parity_Interval_Upper",
        "Near_Money",
    ], "matched pairs")
    require_columns(m, ["Snapshot_Timestamp_UTC", "Spot_Price", "SHA256",
                        "Target_Option_Root", "Quote_Freshness_Verified"], "metadata")
    require_columns(s, ["Expiration_Date", "Target_Maturity_Days",
                        "Days_To_Expiration"], "maturity selection")
    if c.empty or p.empty or len(m) != 1 or s.empty:
        raise ValueError("Expected nonempty candidates/pairs/selection and one snapshot metadata row")

    for df in (c, p, s):
        df["Expiration_Date"] = dates(df["Expiration_Date"])
    for df, label in [(c, "candidates"), (p, "pairs")]:
        if df["Snapshot_ID"].isna().any() or df["Snapshot_ID"].nunique() != 1:
            raise ValueError(f"{label}: expected exactly one identified snapshot")
    snapshot = c["Snapshot_ID"].iloc[0]
    if p["Snapshot_ID"].iloc[0] != snapshot:
        raise ValueError("Candidate and paired snapshot identifiers disagree")

    option_map = {"C": "Call", "CALL": "Call", "P": "Put", "PUT": "Put"}
    c["Option_Type"] = c["Option_Type"].astype(str).str.strip().str.upper().map(option_map)
    if c["Option_Type"].isna().any():
        raise ValueError("Unexpected option type; expected C/P or Call/Put")
    if not c["Contract_Root"].eq("SPXW").all() or str(m["Target_Option_Root"].iloc[0]) != "SPXW":
        raise ValueError("Use only SPXW PM-settled options")
    if c["Contract_Symbol"].isna().any() or c["Contract_Symbol"].duplicated().any():
        raise ValueError("Duplicate or missing contract symbol")
    if c.duplicated(KEY + ["Strike_Price", "Option_Type"]).any() or p.duplicated(KEY + ["Strike_Price"]).any():
        raise ValueError("Duplicate quote or matched-pair key")
    if not flags(c["Candidate_Quote"], "Candidate_Quote").all():
        raise ValueError("Noncandidate present in candidate file")
    if flags(c["Quote_Freshness_Verified"], "Quote_Freshness_Verified").nunique() != 1:
        raise ValueError("Mixed freshness-flag values")
    if flags(c["Quote_Freshness_Verified"], "Quote_Freshness_Verified").iloc[0] != flags(m["Quote_Freshness_Verified"], "metadata freshness").iloc[0]:
        raise ValueError("Freshness flags disagree")
    p["Near_Money"] = flags(p["Near_Money"], "Near_Money")

    floats(c, ["Strike_Price", "Bid", "Ask", "Mid_Price", "Relative_Spread_Pct",
               "Spot_Price", "Days_To_Expiration"], "candidates")
    floats(p, ["Strike_Price", "Bid_Call", "Ask_Call", "Mid_Price_Call",
               "Relative_Spread_Pct_Call", "Bid_Put", "Ask_Put", "Mid_Price_Put",
               "Relative_Spread_Pct_Put", "Days_To_Expiration", "Spot_Price",
               "Call_Minus_Put", "Parity_Interval_Lower", "Parity_Interval_Upper"], "pairs")
    spot = float(m["Spot_Price"].iloc[0])
    if not np.isfinite(spot) or spot <= 0:
        raise ValueError("Invalid spot level")
    ts = pd.to_datetime(m["Snapshot_Timestamp_UTC"].iloc[0], utc=True, errors="raise")
    if pd.isna(ts):
        raise ValueError("Invalid snapshot timestamp")
    if not pd.to_datetime(c["Snapshot_Timestamp_UTC"], utc=True, errors="raise").eq(ts).all():
        raise ValueError("Candidate timestamps differ from metadata")
    local_date = ts.tz_convert("America/New_York").tz_localize(None).normalize()
    for df in (c, p):
        if not np.allclose(df["Spot_Price"], spot, atol=EPS, rtol=0):
            raise ValueError("Spot values disagree")
        if not (df["Strike_Price"] > 0).all():
            raise ValueError("Nonpositive strike")
        if not ((df["Expiration_Date"] - local_date).dt.days == df["Days_To_Expiration"]).all():
            raise ValueError("Calendar day count disagrees with snapshot")
        if not (df["Days_To_Expiration"] > 0).all():
            raise ValueError("Expired or same-day candidate")
    if not ((c["Bid"] > 0) & (c["Ask"] >= c["Bid"])).all():
        raise ValueError("Invalid two-sided candidate quote")
    if not np.allclose(c["Mid_Price"], (c["Bid"] + c["Ask"]) / 2, atol=EPS, rtol=0):
        raise ValueError("Candidate midpoint mismatch")

    # Rebuild matched quotes directly from candidates and reconcile both keys and prices.
    qcols = KEY + ["Strike_Price", "Bid", "Ask", "Mid_Price"]
    expected = c.loc[c["Option_Type"].eq("Call"), qcols].merge(
        c.loc[c["Option_Type"].eq("Put"), qcols],
        on=KEY + ["Strike_Price"], suffixes=("_Call", "_Put"), validate="one_to_one"
    )
    check = p.merge(expected, on=KEY + ["Strike_Price"], how="outer",
                    suffixes=("", "_Rebuilt"), indicator=True, validate="one_to_one")
    if not check["_merge"].eq("both").all():
        raise ValueError("Paired keys do not reconcile to the candidate quotes")
    for col in ["Bid_Call", "Ask_Call", "Mid_Price_Call", "Bid_Put", "Ask_Put", "Mid_Price_Put"]:
        if not np.allclose(check[col], check[col + "_Rebuilt"], atol=EPS, rtol=0):
            raise ValueError(f"Matched value mismatch: {col}")
    for col, expected_value in [
        ("Call_Minus_Put", p["Mid_Price_Call"] - p["Mid_Price_Put"]),
        ("Parity_Interval_Lower", p["Bid_Call"] - p["Ask_Put"]),
        ("Parity_Interval_Upper", p["Ask_Call"] - p["Bid_Put"]),
    ]:
        if not np.allclose(p[col], expected_value, atol=EPS, rtol=0):
            raise ValueError(f"{col} does not reconcile")
    if s["Expiration_Date"].duplicated().any() or not set(s["Expiration_Date"]).issubset(set(c["Expiration_Date"])):
        raise ValueError("Unexpected selected maturity keys")
    return c, p, m, s, snapshot, spot, ts


def interval_feasibility(x, lower, upper):
    """Joint feasibility on calibration pairs; coordinates normalized by spot."""
    # model = a - D*x, where x = K/S - 1 and a = D*(F/S - 1).
    # a + D > 0 implies positive discounted forward.
    X = np.column_stack([np.ones(len(x)), -x])
    A = np.vstack([X, -X, [-1.0, -1.0]])
    b = np.r_[upper, -lower, -1e-10]
    bounds = [(None, None), (1e-10, None)]
    # Fixed tolerance in normalized coordinates is deliberately small.
    lo = linprog([0, 1], A_ub=A, b_ub=b, bounds=bounds, method="highs",
                 options={"primal_feasibility_tolerance": 1e-9})
    if lo.status == 2:
        return "Infeasible", np.nan, np.nan
    if not lo.success:
        return f"Min status {lo.status}", np.nan, np.nan
    hi = linprog([0, -1], A_ub=A, b_ub=b, bounds=bounds, method="highs",
                 options={"primal_feasibility_tolerance": 1e-9})
    if not hi.success:
        return f"Max status {hi.status}", float(lo.x[1]), np.nan
    return "Feasible", float(lo.x[1]), float(hi.x[1])


def fit_parity(sample, spot, time_years, check_intervals=True):
    """Robust, spread-scaled fit; does not constrain an externally unverified rate."""
    if len(sample) < MIN_PAIRS or sample["Strike_Price"].nunique() < MIN_PAIRS:
        return None
    x = (sample["Strike_Price"].to_numpy(float) / spot) - 1.0
    y = sample["Call_Minus_Put"].to_numpy(float) / spot
    lower = sample["Parity_Interval_Lower"].to_numpy(float) / spot
    upper = sample["Parity_Interval_Upper"].to_numpy(float) / spot
    scale = np.maximum((upper - lower) / 2, MIN_SPREAD_SCALE / spot)
    X = np.column_stack([np.ones(len(x)), -x])
    # At least a 1% spot strike span; avoid unstable slopes on a tiny interval.
    if np.ptp(x) < 0.01 or np.linalg.matrix_rank(X) != 2:
        return None
    initial = np.linalg.lstsq(X / scale[:, None], y / scale, rcond=None)[0]
    fit = least_squares(lambda beta: (X @ beta - y) / scale, initial,
                        loss="soft_l1", f_scale=1.0, max_nfev=5000)
    if not fit.success or not np.isfinite(fit.x).all():
        return None
    a, discount = fit.x
    if discount <= 0:
        return None
    forward = spot * (1.0 + a / discount)
    if not np.isfinite(forward) or forward <= 0:
        return None
    rate = -np.log(discount) / time_years * 100
    carry = np.log(forward / spot) / time_years * 100
    model = (X @ fit.x) * spot
    residual = model - sample["Call_Minus_Put"].to_numpy(float)
    inside = (model >= sample["Parity_Interval_Lower"].to_numpy(float) - EPS) & (
        model <= sample["Parity_Interval_Upper"].to_numpy(float) + EPS)
    feasibility, min_d, max_d = ("Not evaluated", np.nan, np.nan)
    if check_intervals:
        feasibility, min_d, max_d = interval_feasibility(x, lower, upper)
    return {
        "Calibration_Pairs": len(sample), "Calibration_Strike_Min": sample["Strike_Price"].min(),
        "Calibration_Strike_Max": sample["Strike_Price"].max(),
        "Discount_Factor": discount, "Forward_Price": forward,
        "Implied_Annual_Rate_Pct": rate, "Implied_Annual_Carry_Pct": carry,
        "Rate_Review_Flag": not (RATE_REVIEW_LOW_PCT <= rate <= RATE_REVIEW_HIGH_PCT),
        "Calibration_Mid_RMSE": float(np.sqrt(np.mean(residual**2))),
        "Calibration_In_Interval_Pct": float(inside.mean() * 100),
        "Calibration_Interval_Feasibility": feasibility,
        "Feasible_Discount_Min": min_d, "Feasible_Discount_Max": max_d,
    }


def calibrate(c, p, s, snapshot, spot, ts):
    records = []
    for expiry, cg in c.groupby("Expiration_Date", sort=True):
        pg = p.loc[p["Expiration_Date"].eq(expiry)]
        near = pg.loc[pg["Near_Money"]]
        tight = near.loc[(near["Relative_Spread_Pct_Call"] <= TIGHT_SPREAD_PCT) &
                         (near["Relative_Spread_Pct_Put"] <= TIGHT_SPREAD_PCT)]
        # SPXW ordinary PM settlement, actual elapsed UTC time / 365 days.
        settle = (expiry + pd.Timedelta(hours=16)).tz_localize("America/New_York").tz_convert("UTC")
        time_years = (settle - ts).total_seconds() / (365 * 24 * 3600)
        if time_years <= 0:
            raise ValueError("Nonpositive time to expiry")
        base = {
            "Snapshot_ID": snapshot, "Expiration_Date": expiry,
            "Days_To_Expiration": int(cg["Days_To_Expiration"].iloc[0]),
            "Snapshot_Timestamp_UTC": ts, "Assumed_Expiry_Timestamp_UTC": settle,
            "Time_To_Expiration_Years": time_years, "Spot_Price": spot,
            "Candidate_Quotes": len(cg), "Matched_Pairs": len(pg), "Near_Money_Pairs": len(near),
            "Tight_Calibration_Pairs": len(tight),
        }
        primary = fit_parity(near, spot, time_years)
        if primary is None:
            records.append({**base, "Calibration_Status": "Not estimable"})
            continue
        tight_fit = fit_parity(tight, spot, time_years, check_intervals=False)
        base.update(primary)
        base["Calibration_Status"] = "Estimated - rate review" if primary["Rate_Review_Flag"] else "Estimated"
        base["Tight_Fit_Status"] = "Estimated" if tight_fit else "Not estimable"
        if tight_fit:
            base.update({
                "Tight_Discount_Factor": tight_fit["Discount_Factor"],
                "Tight_Forward_Price": tight_fit["Forward_Price"],
                "Tight_Implied_Rate_Pct": tight_fit["Implied_Annual_Rate_Pct"],
                "Tight_Forward_Difference_Points": tight_fit["Forward_Price"] - primary["Forward_Price"],
                "Tight_Rate_Difference_PP": tight_fit["Implied_Annual_Rate_Pct"] - primary["Implied_Annual_Rate_Pct"],
            })
        records.append(base)
    out = pd.DataFrame(records)
    if "Discount_Factor" not in out or not out["Discount_Factor"].notna().any():
        raise ValueError("No maturity has sufficient usable near-money parity pairs")
    return out


def parity_checks(p, fit):
    cols = KEY + ["Discount_Factor", "Forward_Price"]
    q = p.merge(fit[cols], on=KEY, how="left", validate="many_to_one")
    q["Parity_Evaluable"] = q["Discount_Factor"].notna()
    q["Fitted_Call_Minus_Put"] = q["Discount_Factor"] * (q["Forward_Price"] - q["Strike_Price"])
    q["Parity_Mid_Residual"] = q["Call_Minus_Put"] - q["Fitted_Call_Minus_Put"]
    q["Parity_Interval_Gap"] = np.maximum(
        0.0, np.maximum(q["Parity_Interval_Lower"] - q["Fitted_Call_Minus_Put"],
                        q["Fitted_Call_Minus_Put"] - q["Parity_Interval_Upper"]))
    q["Parity_Outside_Interval"] = (q["Parity_Interval_Gap"] > EPS).where(q["Parity_Evaluable"], pd.NA).astype("boolean")
    return q


def bounds_checks(c, fit):
    cols = KEY + ["Discount_Factor", "Forward_Price", "Time_To_Expiration_Years"]
    q = c.merge(fit[cols], on=KEY, how="left", validate="many_to_one")
    q["Bounds_Evaluable"] = q["Discount_Factor"].notna()
    d, f, k = q["Discount_Factor"], q["Forward_Price"], q["Strike_Price"]
    is_call = q["Option_Type"].eq("Call")
    q["Price_Lower_Bound"] = np.where(is_call, d * np.maximum(f - k, 0), d * np.maximum(k - f, 0))
    q["Price_Upper_Bound"] = np.where(is_call, d * f, d * k)
    q["Mid_Bound_Violation"] = ((q["Mid_Price"] < q["Price_Lower_Bound"] - EPS) |
                                (q["Mid_Price"] > q["Price_Upper_Bound"] + EPS)).where(q["Bounds_Evaluable"], pd.NA).astype("boolean")
    q["Quote_Interval_Bound_Violation"] = ((q["Ask"] < q["Price_Lower_Bound"] - EPS) |
                                           (q["Bid"] > q["Price_Upper_Bound"] + EPS)).where(q["Bounds_Evaluable"], pd.NA).astype("boolean")
    return q


def strike_checks(q):
    rows = []
    for (sid, expiry, kind), g in q.groupby(KEY + ["Option_Type"], sort=True):
        g = g.sort_values("Strike_Price")
        k, bid, ask, mid = [g[col].to_numpy(float) for col in ("Strike_Price", "Bid", "Ask", "Mid_Price")]
        d = float(g["Discount_Factor"].iloc[0])
        for i in range(len(k) - 1):
            step = k[i+1] - k[i]
            if step <= 0:
                raise ValueError("Nonincreasing strike grid")
            diff = mid[i+1] - mid[i]
            low_diff, high_diff = bid[i+1] - ask[i], ask[i+1] - bid[i]
            # Call decreases, put increases. Separate slope cap uses fitted D.
            if kind == "Call":
                mono_mid = diff > EPS
                mono_interval = low_diff > EPS
                cap_mid = diff < -d * step - EPS if np.isfinite(d) else pd.NA
                cap_interval = high_diff < -d * step - EPS if np.isfinite(d) else pd.NA
            else:
                mono_mid = diff < -EPS
                mono_interval = high_diff < -EPS
                cap_mid = diff > d * step + EPS if np.isfinite(d) else pd.NA
                cap_interval = low_diff > d * step + EPS if np.isfinite(d) else pd.NA
            rows.append((sid, expiry, kind, "Monotonicity", k[i], k[i+1], np.nan,
                         bool(mono_mid), bool(mono_interval)))
            rows.append((sid, expiry, kind, "Vertical spread cap", k[i], k[i+1], np.nan,
                         cap_mid, cap_interval))
        # Nonuniform-grid convexity: middle quote <= linearly interpolated wings.
        for i in range(1, len(k)-1):
            w = (k[i+1] - k[i]) / (k[i+1] - k[i-1])
            wing_mid = w * mid[i-1] + (1-w) * mid[i+1]
            wing_ask = w * ask[i-1] + (1-w) * ask[i+1]
            rows.append((sid, expiry, kind, "Convexity", k[i-1], k[i], k[i+1],
                         bool(mid[i] > wing_mid + EPS), bool(bid[i] > wing_ask + EPS)))
    result = pd.DataFrame(rows, columns=KEY + [
        "Option_Type", "Check", "Strike_1", "Strike_2", "Strike_3",
        "Midpoint_Violation", "Quote_Interval_Violation"])
    for col in ("Midpoint_Violation", "Quote_Interval_Violation"):
        result[col] = result[col].astype("boolean")
    return result


def summarise(fit, parity, bounds, strikes):
    rows = []
    for (sid, expiry), g in bounds.groupby(KEY, sort=True):
        pg = parity.loc[parity["Expiration_Date"].eq(expiry)]
        evaluable = pg.loc[pg["Parity_Evaluable"]]
        sg = strikes.loc[strikes["Expiration_Date"].eq(expiry)]
        record = {
            "Snapshot_ID": sid, "Expiration_Date": expiry,
            "Candidate_Quotes": len(g), "Matched_Pairs": len(pg),
            "Evaluable_Parity_Pairs": len(evaluable),
            "Parity_Outside_Interval": int(evaluable["Parity_Outside_Interval"].sum()),
            "Near_Money_Parity_Pairs": int(evaluable["Near_Money"].sum()),
            "Near_Money_Parity_Outside_Interval": int(evaluable.loc[evaluable["Near_Money"], "Parity_Outside_Interval"].sum()),
            "Mean_Absolute_Parity_Mid_Residual": evaluable["Parity_Mid_Residual"].abs().mean(),
            "Median_Parity_Interval_Gap": evaluable["Parity_Interval_Gap"].median(),
            "Max_Parity_Interval_Gap": evaluable["Parity_Interval_Gap"].max(),
            "Evaluable_Bounds": int(g["Bounds_Evaluable"].sum()),
            "Mid_Bound_Violations": int(g["Mid_Bound_Violation"].sum()),
            "Quote_Interval_Bound_Violations": int(g["Quote_Interval_Bound_Violation"].sum()),
        }
        for name, subgroup in sg.groupby("Check"):
            prefix = name.replace(" ", "_")
            record[f"{prefix}_Checks"] = int(subgroup["Midpoint_Violation"].notna().sum())
            record[f"{prefix}_Mid_Violations"] = int(subgroup["Midpoint_Violation"].sum())
            record[f"{prefix}_Interval_Violations"] = int(subgroup["Quote_Interval_Violation"].sum())
        rows.append(record)
    out = pd.DataFrame(rows)
    out["Parity_Inside_Interval_Pct"] = np.where(
        out["Evaluable_Parity_Pairs"] > 0,
        100 * (1 - out["Parity_Outside_Interval"] / out["Evaluable_Parity_Pairs"]), np.nan)
    if len(out) != len(fit):
        raise ValueError("Expiration summary count mismatch")
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, default=ROOT / "data" / "processed")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "data" / "processed")
    args = parser.parse_args()
    inp, out = args.input_dir.resolve(), args.output_dir.resolve()
    before = {name: sha256(inp / name) for name in INPUTS}
    c, p, m, s, snapshot, spot, ts = read_inputs(inp)
    print("\nMILESTONE 6C.2B - SPXW economic consistency")
    print(f"Snapshot: {ts} | SPX: {spot:.4f} | Cboe source SHA256: {m['SHA256'].iloc[0]}")
    print(f"Candidates: {len(c)} | matched pairs: {len(p)} | near money: {int(p['Near_Money'].sum())}")
    print("Time basis: elapsed ACT/365F, assumed ordinary 16:00 ET SPXW expiry.")
    print("Rates estimated from parity; no external rate or dividend assumption. Review flags are heuristic.")
    print("Individual quote timing not established; interval violations are diagnostics.")

    fit = calibrate(c, p, s, snapshot, spot, ts)
    parity = parity_checks(p, fit)
    bounds = bounds_checks(c, fit)
    strikes = strike_checks(bounds)
    summary = summarise(fit, parity, bounds, strikes)
    selected = s[["Expiration_Date", "Target_Maturity_Days"]].merge(
        fit, on="Expiration_Date", how="left", validate="one_to_one").merge(
        summary.drop(columns=["Candidate_Quotes", "Matched_Pairs"]), on=KEY, how="left",
        validate="one_to_one")
    estimated = fit["Discount_Factor"].notna()
    if not (fit.loc[estimated, "Discount_Factor"] > 0).all() or not (fit.loc[estimated, "Forward_Price"] > 0).all():
        raise ValueError("Nonpositive fitted discount or forward")
    if not (len(parity) == len(p) and len(bounds) == len(c) and len(selected) == len(s)):
        raise ValueError("Output row count mismatch")
    after = {name: sha256(inp / name) for name in INPUTS}
    if before != after:
        raise ValueError("Input file changed during execution")

    print("\nForward calibration - all expirations:")
    columns = ["Expiration_Date", "Days_To_Expiration", "Near_Money_Pairs",
               "Discount_Factor", "Forward_Price", "Implied_Annual_Rate_Pct",
               "Calibration_In_Interval_Pct", "Calibration_Interval_Feasibility",
               "Calibration_Status"]
    print(fit[columns].to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    print("\nSelected maturities and tighter-spread sensitivity:")
    columns = ["Target_Maturity_Days", "Expiration_Date", "Discount_Factor",
               "Forward_Price", "Implied_Annual_Rate_Pct", "Tight_Calibration_Pairs",
               "Tight_Forward_Difference_Points", "Tight_Rate_Difference_PP",
               "Parity_Inside_Interval_Pct", "Quote_Interval_Bound_Violations"]
    print(selected.reindex(columns=columns).to_string(index=False, float_format=lambda x: f"{x:.5f}"))

    eval_p = parity.loc[parity["Parity_Evaluable"]]
    eval_b = bounds.loc[bounds["Bounds_Evaluable"]]
    print("\nOverall parity / model-dependent price bounds:")
    print(f"Evaluable parity pairs: {len(eval_p)} / {len(parity)}")
    print(f"Midpoint parity MAE: {eval_p['Parity_Mid_Residual'].abs().mean():.6f} index points")
    print(f"Outside fitted parity interval: {int(eval_p['Parity_Outside_Interval'].sum())} / {len(eval_p)}")
    print(f"Evaluable price bounds: {len(eval_b)} / {len(bounds)}")
    print(f"Midpoint bound violations: {int(eval_b['Mid_Bound_Violation'].sum())}")
    print(f"Entire quote outside bounds: {int(eval_b['Quote_Interval_Bound_Violation'].sum())}")
    print("\nLocal strike diagnostics (not global arbitrage certification):")
    print(strikes.groupby("Check").agg(
        Evaluable=("Midpoint_Violation", "count"),
        Mid_Violations=("Midpoint_Violation", "sum"),
        Interval_Violations=("Quote_Interval_Violation", "sum")
    ).to_string())

    tight_status = fit.get("Tight_Fit_Status", pd.Series("", index=fit.index))
    valid = {
        "Candidate_Quotes": len(c), "Matched_Pairs": len(p),
        "Maturities": len(fit), "Estimated_Maturities": int(estimated.sum()),
        "Rate_Review_Maturities": int(fit.loc[estimated, "Rate_Review_Flag"].sum()),
        "Feasible_Calibration_Intervals": int(fit["Calibration_Interval_Feasibility"].eq("Feasible").sum()),
        "Tight_Sensitivity_Estimated": int(tight_status.eq("Estimated").sum()),
        "Selected_Maturities": len(selected),
        "Selected_Maturities_Estimated": int(selected["Discount_Factor"].notna().sum()),
        "Candidate_And_Pair_Reconciliation": True, "Input_Hashes_Unchanged": True,
        "Quote_Freshness_Verified": bool(flags(m["Quote_Freshness_Verified"], "metadata freshness").iloc[0]),
        "Global_No_Arbitrage_Certified": False,
    }
    validation = pd.DataFrame([valid])
    print("\nFinal economic consistency validation:")
    for k, v in valid.items():
        print(f"{k}: {v}")

    tables = {
        "option_forward_calibration.csv": fit,
        "option_parity_diagnostics.csv": parity,
        "option_price_bound_diagnostics.csv": bounds,
        "option_strike_diagnostics.csv": strikes,
        "option_economic_consistency_summary.csv": summary,
        "option_forward_selected_maturities.csv": selected,
        "option_economic_consistency_validation.csv": validation,
    }
    out.mkdir(parents=True, exist_ok=True)
    for name, frame in tables.items():
        dest = out / name
        temp = dest.with_suffix(".csv.tmp")
        frame.to_csv(temp, index=False)
        temp.replace(dest)
    print(f"\nSaved {len(tables)} derived datasets to {out}")
    print("Original cleaned inputs preserved. Review rate flags, interval gaps and selected maturity diagnostics before IV inversion.")


if __name__ == "__main__":
    main()

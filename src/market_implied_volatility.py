"""Milestone 6C.3: market-implied SPXW volatility smiles and skew.

Uses the frozen 2026-12-28 snapshot (or another consistently calibrated input).
Forward Black-Scholes inversion on observed bid, midpoint and ask; no vendor IV
used in estimation. Primary smile uses OTM options only. Model diagnostics and
heuristic quality screens are preserved rather than changing quotes. Does not
certify global static arbitrage or estimate a smooth density.
"""
from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import brentq, least_squares
from scipy.special import ndtr


ROOT = Path(__file__).resolve().parent.parent
KEY = ["Snapshot_ID", "Expiration_Date"]
INPUTS = [
    "option_chain_candidates.csv",
    "option_chain_matched_pairs.csv",
    "option_forward_calibration.csv",
    "option_chain_maturity_selection.csv",
    "option_chain_metadata.csv",
]
SIGMA_MAX = 10.0          # 1000% annualised volatility numerical search cap
VEGA_MIN = 0.10           # index points per one volatility percentage point
IV_BAND_MAX_PP = 5.0      # heuristic quality screen, not an arbitrage condition
TIGHT_SPREAD_PCT = 10.0
CENTRAL_LOG_MONEYNESS = 0.25
MAX_LOG_INTERP_GAP = 0.04  # prohibit interpolation across very large strike gaps
MAX_DELTA_INTERP_GAP = 0.15
REPRICE_TOL = 1e-6        # index points
SHORT_DAYS = 7


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def require(df, names, label):
    missing = set(names) - set(df.columns)
    if missing:
        raise ValueError(f"{label}: missing columns {sorted(missing)}")


def boolean(values, label):
    out = values.astype(str).str.strip().str.lower().map(
        {"true": True, "false": False, "1": True, "0": False})
    if out.isna().any():
        raise ValueError(f"{label}: could not parse boolean values")
    return out.astype(bool)


def numeric(df, names, label):
    for col in names:
        df[col] = pd.to_numeric(df[col], errors="raise")
        if not np.isfinite(df[col]).all():
            raise ValueError(f"{label}: non-finite {col}")


def load(folder):
    q, p, f, s, meta = [pd.read_csv(folder / name) for name in INPUTS]
    require(q, KEY + ["Contract_Symbol", "Contract_Root", "Option_Type", "Strike_Price",
                      "Bid", "Ask", "Mid_Price", "Relative_Spread_Pct", "Spot_Price",
                      "Days_To_Expiration", "Snapshot_Timestamp_UTC", "Vendor_IV_Raw",
                      "Candidate_Quote"], "quotes")
    require(p, KEY + ["Strike_Price", "Near_Money", "Call_Minus_Put",
                      "Parity_Interval_Lower", "Parity_Interval_Upper"], "pairs")
    require(f, KEY + ["Candidate_Quotes", "Matched_Pairs", "Near_Money_Pairs", "Spot_Price",
                      "Time_To_Expiration_Years", "Discount_Factor", "Forward_Price",
                      "Implied_Annual_Rate_Pct", "Days_To_Expiration", "Calibration_Status",
                      "Snapshot_Timestamp_UTC"], "forward calibration")
    require(s, ["Expiration_Date", "Target_Maturity_Days"], "selection")
    require(meta, ["Snapshot_Timestamp_UTC", "Spot_Price", "SHA256", "Quote_Freshness_Verified"], "metadata")
    if q.empty or p.empty or f.empty or s.empty or len(meta) != 1:
        raise ValueError("Empty inputs or multiple metadata rows")
    for df in [q, p, f, s]:
        df["Expiration_Date"] = pd.to_datetime(df["Expiration_Date"], errors="raise").dt.normalize()
    snapshot = q["Snapshot_ID"].iloc[0]
    for df in [q, p, f]:
        if not df["Snapshot_ID"].eq(snapshot).all():
            raise ValueError("Snapshot identifier mismatch")
    ts = pd.Timestamp(pd.to_datetime(meta["Snapshot_Timestamp_UTC"].iloc[0], utc=True))
    if pd.isna(ts):
        raise ValueError("Invalid metadata timestamp")
    for df in [q, f]:
        if not pd.to_datetime(df["Snapshot_Timestamp_UTC"], utc=True).eq(ts).all():
            raise ValueError("Snapshot timestamp mismatch")
    spot = float(meta["Spot_Price"].iloc[0])
    if not np.isfinite(spot) or spot <= 0:
        raise ValueError("Invalid spot")
    q["Option_Type"] = q["Option_Type"].astype(str).str.strip().str.upper().map(
        {"CALL": "Call", "C": "Call", "PUT": "Put", "P": "Put"})
    if q["Option_Type"].isna().any() or not q["Contract_Root"].eq("SPXW").all():
        raise ValueError("Non-SPXW or unrecognised option type")
    if not boolean(q["Candidate_Quote"], "Candidate_Quote").all():
        raise ValueError("Noncandidate quote present")
    p["Near_Money"] = boolean(p["Near_Money"], "Near_Money")
    numeric(q, ["Strike_Price", "Bid", "Ask", "Mid_Price", "Relative_Spread_Pct", "Spot_Price", "Days_To_Expiration"], "quotes")
    numeric(p, ["Strike_Price", "Call_Minus_Put", "Parity_Interval_Lower", "Parity_Interval_Upper"], "pairs")
    for col in ["Discount_Factor", "Forward_Price", "Implied_Annual_Rate_Pct"]:
        f[col] = pd.to_numeric(f[col], errors="raise")
    numeric(f, ["Time_To_Expiration_Years", "Spot_Price", "Days_To_Expiration"], "forwards")
    if not np.allclose(q["Spot_Price"], spot, rtol=0, atol=1e-6) or not np.allclose(f["Spot_Price"], spot, rtol=0, atol=1e-6):
        raise ValueError("Spot mismatch")
    if not ((q["Bid"] > 0) & (q["Ask"] >= q["Bid"]) & (q["Strike_Price"] > 0) & (q["Days_To_Expiration"] > 0)).all():
        raise ValueError("Invalid candidate quote")
    if not np.allclose(q["Mid_Price"], (q["Bid"]+q["Ask"])/2, rtol=0, atol=1e-6):
        raise ValueError("Midpoint mismatch")
    if q.duplicated(KEY + ["Strike_Price", "Option_Type"]).any() or q["Contract_Symbol"].duplicated().any() or p.duplicated(KEY + ["Strike_Price"]).any() or f.duplicated(KEY).any():
        raise ValueError("Duplicate quote, pair, or calibration key")
    if set(f["Expiration_Date"]) != set(q["Expiration_Date"]) or not set(p["Expiration_Date"]).issubset(set(f["Expiration_Date"])):
        raise ValueError("Expiration coverage mismatch")
    for expiry, g in f.groupby("Expiration_Date"):
        row = g.iloc[0]
        pg = p.loc[p["Expiration_Date"].eq(expiry)]
        qg = q.loc[q["Expiration_Date"].eq(expiry)]
        if len(pg) != int(row["Matched_Pairs"]) or int(pg["Near_Money"].sum()) != int(row["Near_Money_Pairs"]) or len(qg) != int(row["Candidate_Quotes"]):
            raise ValueError(f"Calibration input count mismatch: {expiry.date()}")
        if not qg["Days_To_Expiration"].eq(row["Days_To_Expiration"]).all():
            raise ValueError("Maturity day count mismatch")
    estimated = f["Discount_Factor"].notna() & f["Forward_Price"].notna()
    if not ((f.loc[estimated, "Discount_Factor"] > 0) & (f.loc[estimated, "Forward_Price"] > 0)).all():
        raise ValueError("Nonpositive calibrated model inputs")
    if not np.isfinite(f.loc[estimated, ["Discount_Factor", "Forward_Price"]]).all().all():
        raise ValueError("Non-finite calibrated model inputs")
    if not (f["Time_To_Expiration_Years"] > 0).all():
        raise ValueError("Nonpositive time to expiry")
    if s["Expiration_Date"].duplicated().any() or not set(s["Expiration_Date"]).issubset(set(f["Expiration_Date"])):
        raise ValueError("Invalid maturity selection")
    fcols = KEY + ["Time_To_Expiration_Years", "Discount_Factor", "Forward_Price",
                   "Implied_Annual_Rate_Pct", "Calibration_Status"]
    q = q.merge(f[fcols], on=KEY, how="left", validate="many_to_one")
    q["Vendor_IV_Raw"] = pd.to_numeric(q["Vendor_IV_Raw"], errors="coerce")
    return q, p, f, s, meta, snapshot, spot, ts


def price_bounds(F, K, D, is_call):
    return (D*max(F-K, 0.0), D*F) if is_call else (D*max(K-F, 0.0), D*K)


def forward_price(F, K, T, D, sigma, is_call):
    """Discounted Black formula. Use the OTM leg plus intrinsic for ITM."""
    lo, _ = price_bounds(F, K, D, is_call)
    if sigma <= 0:
        return lo
    v = sigma*np.sqrt(T)
    d1 = np.log(F/K)/v + 0.5*v
    d2 = d1-v
    if F >= K:
        otm = D*max(K*ndtr(-d2)-F*ndtr(-d1), 0.0)
    else:
        otm = D*max(F*ndtr(d1)-K*ndtr(d2), 0.0)
    return lo + otm


def solve_iv(price, F, K, T, D, is_call, endpoint="mid"):
    """Return IV in decimals, status, repricing error (not for clipped endpoints)."""
    if not np.isfinite([price, F, K, T, D]).all() or min(F, K, T, D) <= 0:
        return np.nan, "Invalid model inputs", np.nan
    lo, hi = price_bounds(F,K,D,is_call)
    tol = 1e-9 * max(1.0, hi)
    if price < lo-tol:
        if endpoint == "bid":
            return 0.0, "Bid below bound - lower IV zero", np.nan
        return np.nan, "Below lower bound", np.nan
    if price <= lo+tol:
        if endpoint != "mid":
            return 0.0, "Near lower bound - IV zero", np.nan
        return np.nan, "Near lower bound", np.nan
    if price >= hi-tol:
        return np.nan, "At or above upper bound", np.nan
    at_max = forward_price(F,K,T,D,SIGMA_MAX,is_call)
    if price > at_max:
        return np.nan, "Above 1000% solver range", np.nan
    try:
        sigma = brentq(lambda x: forward_price(F,K,T,D,x,is_call)-price,
                       0.0, SIGMA_MAX, xtol=1e-12, rtol=1e-12, maxiter=200)
    except (ValueError, RuntimeError):
        return np.nan, "Solver failed", np.nan
    error = abs(forward_price(F,K,T,D,sigma,is_call)-price)
    if not np.isfinite(sigma) or error > REPRICE_TOL:
        return np.nan, "Repricing validation failed", error
    return sigma, "Solved", error


def invert_quotes(q):
    records=[]
    for row in q.itertuples(index=False):
        F, K, T, D = row.Forward_Price, row.Strike_Price, row.Time_To_Expiration_Years, row.Discount_Factor
        call = row.Option_Type == "Call"
        valid = np.isfinite([F,K,T,D]).all() and min(F,K,T,D)>0
        record = {}
        if valid:
            lo, hi = price_bounds(F,K,D,call)
            logmoney = np.log(K/F)
            otm = (call and K>=F) or ((not call) and K<F)
        else:
            lo=hi=logmoney=np.nan
            otm=False
        record.update({"Price_Lower_Bound": lo, "Price_Upper_Bound": hi,
                       "Log_Strike_To_Forward": logmoney,
                       "Strike_To_Forward": K/F if valid else np.nan,
                       "Preferred_OTM_Quote": otm})
        for label, px in [("Mid",row.Mid_Price),("Bid",row.Bid),("Ask",row.Ask)]:
            vol,status,error = solve_iv(px,F,K,T,D,call,label.lower())
            record[f"{label}_IV_Pct"] = 100*vol
            record[f"{label}_IV_Status"] = status
            if label=="Mid":
                record["Mid_Repricing_Absolute_Error"] = error
        sigma=record["Mid_IV_Pct"]/100
        if np.isfinite(sigma) and sigma>0:
            v=sigma*np.sqrt(T)
            d1=np.log(F/K)/v+0.5*v
            record["Vega_Per_1PP"] = D*F*np.exp(-0.5*d1*d1)/np.sqrt(2*np.pi)*np.sqrt(T)*0.01
            record["Forward_Delta_Undiscounted"] = ndtr(d1) if call else -ndtr(-d1)
        else:
            record["Vega_Per_1PP"]=np.nan
            record["Forward_Delta_Undiscounted"]=np.nan
        record["IV_Bid_Ask_Width_PP"] = record["Ask_IV_Pct"] - record["Bid_IV_Pct"]
        records.append(record)
    out=pd.concat([q.reset_index(drop=True),pd.DataFrame(records)],axis=1)
    solved = out["Mid_IV_Status"].eq("Solved")
    finite_band = np.isfinite(out["Bid_IV_Pct"]) & np.isfinite(out["Ask_IV_Pct"])
    if ((out["IV_Bid_Ask_Width_PP"] < -1e-7) & finite_band).any():
        raise ValueError("Inverted bid/ask IV band")
    if ((solved & finite_band) & ((out["Mid_IV_Pct"] < out["Bid_IV_Pct"]-1e-6) |
                                    (out["Mid_IV_Pct"] > out["Ask_IV_Pct"]+1e-6))).any():
        raise ValueError("Solved midpoint IV lies outside IV band")
    out["Low_Vega_Flag"] = out["Vega_Per_1PP"] < VEGA_MIN
    out["Wide_IV_Band_Flag"] = out["IV_Bid_Ask_Width_PP"] > IV_BAND_MAX_PP
    out["Smile_Candidate"] = (out["Preferred_OTM_Quote"] & solved & finite_band &
                              out["Vega_Per_1PP"].ge(VEGA_MIN) &
                              out["IV_Bid_Ask_Width_PP"].le(IV_BAND_MAX_PP) &
                              out["IV_Bid_Ask_Width_PP"].ge(-1e-7))
    out["Tight_Smile_Candidate"] = out["Smile_Candidate"] & out["Relative_Spread_Pct"].le(TIGHT_SPREAD_PCT)
    out["Central_Smile_Flag"] = out["Log_Strike_To_Forward"].abs().le(CENTRAL_LOG_MONEYNESS)
    out["Smile_Screen_Status"] = np.select(
        [~out["Preferred_OTM_Quote"], ~solved, ~finite_band, out["Low_Vega_Flag"], out["Wide_IV_Band_Flag"]],
        ["Not preferred OTM", "Mid IV not solved", "IV band unbounded/unsolved", "Low vega", "Wide IV band"],
        default="Smile candidate")
    return out


def variance_interp(x, iv, T, target, gap=MAX_LOG_INTERP_GAP):
    """Linear interpolation of total variance; no extrapolation."""
    x=np.asarray(x,float); iv=np.asarray(iv,float)
    keep=np.isfinite(x) & np.isfinite(iv)
    x,iv=x[keep],iv[keep]
    if len(x)==0:
        return np.nan
    order=np.argsort(x); x,iv=x[order],iv[order]
    exact=np.isclose(x,target,atol=1e-12,rtol=0)
    if exact.any():
        return float(np.mean(iv[exact]))
    i=np.searchsorted(x,target)
    if i==0 or i==len(x) or x[i]-x[i-1]>gap or x[i]<=x[i-1]:
        return np.nan
    w=(target-x[i-1])/(x[i]-x[i-1])
    var=T*((1-w)*(iv[i-1]/100)**2+w*(iv[i]/100)**2)
    return 100*np.sqrt(max(var/T,0))


def delta_iv(g, kind, T):
    """Find a unique adjacent crossing of absolute 25% forward delta."""
    z=g.loc[g["Option_Type"].eq(kind)].sort_values("Strike_Price")
    x=z["Log_Strike_To_Forward"].to_numpy(float)
    d=z["Forward_Delta_Undiscounted"].abs().to_numpy(float)
    iv=z["Mid_IV_Pct"].to_numpy(float)
    target=.25
    exact=np.isclose(d,target,atol=1e-10,rtol=0)
    if exact.sum()==1:
        return float(iv[exact][0])
    if exact.sum()>1:
        return np.nan
    crossings=np.flatnonzero((d[:-1]-target)*(d[1:]-target)<0)
    if len(crossings)!=1:
        return np.nan
    i=crossings[0]
    if abs(d[i+1]-d[i])>MAX_DELTA_INTERP_GAP or abs(x[i+1]-x[i])>MAX_LOG_INTERP_GAP:
        return np.nan
    return variance_interp(d[i:i+2],iv[i:i+2],T,target,MAX_DELTA_INTERP_GAP)


def smile_summary(iv, f):
    rows=[]
    for (sid,expiry),g in iv.groupby(KEY,sort=True):
        otm=g.loc[g["Preferred_OTM_Quote"]]
        good=g.loc[g["Smile_Candidate"]]
        tight=g.loc[g["Tight_Smile_Candidate"]]
        t=float(g["Time_To_Expiration_Years"].iloc[0])
        rec={
            "Snapshot_ID":sid,"Expiration_Date":expiry,
            "Days_To_Expiration":int(g["Days_To_Expiration"].iloc[0]),
            "Time_To_Expiration_Years":t,"Forward_Price":g["Forward_Price"].iloc[0],
            "Discount_Factor":g["Discount_Factor"].iloc[0],
            "Implied_Annual_Rate_Pct":g["Implied_Annual_Rate_Pct"].iloc[0],
            "Candidate_Quotes":len(g),"Mid_IV_Solved":int(g["Mid_IV_Status"].eq("Solved").sum()),
            "OTM_Quotes":len(otm),"OTM_Mid_IV_Solved":int(otm["Mid_IV_Status"].eq("Solved").sum()),
            "Smile_Candidates":len(good),"Tight_Smile_Candidates":len(tight),
            "Smile_Puts":int(good["Option_Type"].eq("Put").sum()),
            "Smile_Calls":int(good["Option_Type"].eq("Call").sum()),
            "Min_Strike_To_Forward":good["Strike_To_Forward"].min(),
            "Max_Strike_To_Forward":good["Strike_To_Forward"].max(),
            "Median_IV_Band_PP":good["IV_Bid_Ask_Width_PP"].median(),
        }
        x=good["Log_Strike_To_Forward"]
        for label,target in [("ATM",0),("M95",np.log(.95)),("M105",np.log(1.05))]:
            rec[f"{label}_IV_Pct"]=variance_interp(x,good["Mid_IV_Pct"],t,target)
        for label in ["Bid","Ask"]:
            rec[f"ATM_{label}_IV_Pct"]=variance_interp(x,good[f"{label}_IV_Pct"],t,0)
        rec["Tight_ATM_IV_Pct"]=variance_interp(tight["Log_Strike_To_Forward"],tight["Mid_IV_Pct"],t,0)
        rec["M95_Minus_M105_IV_PP"]=rec["M95_IV_Pct"]-rec["M105_IV_Pct"]
        rec["Put_25Delta_IV_Pct"]=delta_iv(good,"Put",t)
        rec["Call_25Delta_IV_Pct"]=delta_iv(good,"Call",t)
        rec["Put_Minus_Call_25Delta_IV_PP"]=rec["Put_25Delta_IV_Pct"]-rec["Call_25Delta_IV_Pct"]
        rows.append(rec)
    summary=pd.DataFrame(rows)
    if len(summary)!=len(f):
        raise ValueError("Maturity summary mismatch")
    return summary


def short_rate_sensitivity(iv,p,f):
    # Use the parity-implied rate closest to 30 days as an illustrative anchor.
    # This is NOT an external observed risk-free rate.
    anchor=f.loc[f["Implied_Annual_Rate_Pct"].notna() & f["Days_To_Expiration"].between(20,45)].copy()
    if anchor.empty:
        return pd.DataFrame(), pd.DataFrame()
    anchor["Distance"]=(anchor["Days_To_Expiration"]-30).abs()
    anchor=anchor.sort_values(["Distance","Expiration_Date"]).iloc[0]
    rate=float(anchor["Implied_Annual_Rate_Pct"])/100
    result=[]; details=[]
    for _,row in f.loc[f["Days_To_Expiration"].le(SHORT_DAYS) & f["Discount_Factor"].notna()].iterrows():
        expiry=row["Expiration_Date"]; t=row["Time_To_Expiration_Years"]
        D_alt=np.exp(-rate*t)
        pg=p.loc[p["Expiration_Date"].eq(expiry) & p["Near_Money"]]
        if len(pg)<10:
            continue
        k=pg["Strike_Price"].to_numpy(float)
        y=pg["Call_Minus_Put"].to_numpy(float)
        scale=np.maximum((pg["Parity_Interval_Upper"].to_numpy(float)-pg["Parity_Interval_Lower"].to_numpy(float))/2,.05)
        fit=least_squares(lambda fwd: (D_alt*(fwd[0]-k)-y)/scale,
                          [float(row["Forward_Price"])], bounds=([1e-6],[np.inf]),
                          loss="soft_l1", f_scale=1.0, max_nfev=2000)
        if not fit.success or not np.isfinite(fit.x).all():
            continue
        F_alt=float(fit.x[0])
        g=iv.loc[iv["Expiration_Date"].eq(expiry)&iv["Smile_Candidate"]]
        full=iv.loc[iv["Expiration_Date"].eq(expiry)]
        local=[]
        for q in g.itertuples(index=False):
            call=q.Option_Type=="Call"; K=q.Strike_Price
            if not ((call and K>=F_alt) or (not call and K<F_alt)):
                continue
            vol,status,_=solve_iv(q.Mid_Price,F_alt,K,t,D_alt,call)
            local.append({
                "Snapshot_ID":q.Snapshot_ID,"Expiration_Date":expiry,"Contract_Symbol":q.Contract_Symbol,
                "Option_Type":q.Option_Type,"Strike_Price":K,"Original_Mid_IV_Pct":q.Mid_IV_Pct,
                "Alternative_Mid_IV_Pct":100*vol,"Alternative_IV_Status":status,
                "Alternative_Minus_Original_IV_PP":100*vol-q.Mid_IV_Pct,
                "Alternative_Log_Strike_To_Forward":np.log(K/F_alt)})
        df=pd.DataFrame(local)
        if not df.empty:
            details.append(df)
            good=df.loc[df["Alternative_IV_Status"].eq("Solved")]
            diff=good["Alternative_Minus_Original_IV_PP"].abs()
            atm_alt=variance_interp(good["Alternative_Log_Strike_To_Forward"],good["Alternative_Mid_IV_Pct"],t,0)
        else:
            diff=pd.Series(dtype=float); atm_alt=np.nan
        # Reconstruct both ATM brackets using the same common solved contracts
        # and their original/alternative coordinates, with no extrapolation.
        common=full.loc[full["Contract_Symbol"].isin(good["Contract_Symbol"])] if not df.empty else full.iloc[0:0]
        atm_orig=variance_interp(common["Log_Strike_To_Forward"],common["Mid_IV_Pct"],t,0)
        result.append({
            "Snapshot_ID":row["Snapshot_ID"],"Expiration_Date":expiry,
            "Days_To_Expiration":row["Days_To_Expiration"],"Anchor_Expiration_Date":anchor["Expiration_Date"],
            "Anchor_Implied_Rate_Pct":100*rate,"Original_Discount_Factor":row["Discount_Factor"],
            "Alternative_Discount_Factor":D_alt,"Original_Forward":row["Forward_Price"],
            "Alternative_Forward":F_alt,"Forward_Change_Points":F_alt-row["Forward_Price"],
            "Common_Solved_Smile_Quotes":len(diff),"Mean_Abs_IV_Change_PP":diff.mean(),
            "Max_Abs_IV_Change_PP":diff.max(),"Common_Original_ATM_IV_Pct":atm_orig,
            "Common_Alternative_ATM_IV_Pct":atm_alt,"ATM_IV_Change_PP":atm_alt-atm_orig})
    return pd.DataFrame(result),pd.concat(details,ignore_index=True) if details else pd.DataFrame()


def vendor_comparison(iv):
    v=iv.loc[iv["Smile_Candidate"] & iv["Vendor_IV_Raw"].gt(0) &
             np.isfinite(iv["Vendor_IV_Raw"])].copy()
    if v.empty:
        return pd.DataFrame([{"Interpretation":"No usable vendor comparisons","Observations":0}])
    rows=[]
    for label,mult in [("Raw as decimal volatility",100),("Raw as percent volatility",1)]:
        diff=v["Vendor_IV_Raw"]*mult-v["Mid_IV_Pct"]
        rows.append({"Interpretation":label,"Observations":len(v),
                     "Mean_Error_PP":diff.mean(),"Median_Absolute_Error_PP":diff.abs().median(),
                     "Mean_Absolute_Error_PP":diff.abs().mean(),
                     "RMSE_PP":np.sqrt((diff**2).mean())})
    return pd.DataFrame(rows)


def plots(iv,summary,selected,folder,ts):
    folder.mkdir(parents=True,exist_ok=True)
    plt.style.use("seaborn-v0_8-whitegrid")
    color={"Put":"#b95640","Call":"#087e8b"}
    fig,axes=plt.subplots(2,3,figsize=(14,8),layout="constrained")
    for ax,(_,r) in zip(axes.flat,selected.iterrows()):
        g=iv.loc[iv["Smile_Candidate"] & iv["Central_Smile_Flag"] & iv["Expiration_Date"].eq(r["Expiration_Date"])].sort_values("Strike_Price")
        for kind in ["Put","Call"]:
            z=g.loc[g["Option_Type"].eq(kind)]
            x=z["Strike_To_Forward"]*100
            ax.scatter(x,z["Mid_IV_Pct"],s=10,color=color[kind],label=f"OTM {kind.lower()}",alpha=.85)
            ax.vlines(x,z["Bid_IV_Pct"],z["Ask_IV_Pct"],color=color[kind],alpha=.25,lw=.6)
        ax.axvline(100,color="#666666",lw=1,ls="--")
        ax.set_title(f"{r['Expiration_Date']:%d %b %Y} · {int(r['Days_To_Expiration'])} days")
        ax.set_xlabel("Strike / forward (%)")
        ax.set_ylabel("Annualised implied volatility (%)")
        if len(g):
            ax.legend(loc="best",fontsize=8,frameon=False)
        else:
            ax.text(.5,.5,"No screened quotes",transform=ax.transAxes,ha="center")
    for ax in list(axes.flat)[len(selected):]:
        ax.axis("off")
    fig.suptitle(f"SPXW market-implied volatility smiles | {ts:%d %b %Y %H:%M} UTC\nScreened OTM midpoint IV and bid–ask intervals; unsmoothed quotes",fontsize=14)
    fig.savefig(folder/"spx_market_iv_smiles.png",dpi=180,bbox_inches="tight")
    plt.close(fig)
    fig,ax=plt.subplots(figsize=(10,5),layout="constrained")
    z=summary.sort_values("Time_To_Expiration_Years")
    x=z["Time_To_Expiration_Years"]*365
    ax.plot(x,z["ATM_IV_Pct"],"o-",ms=3,color="#087e8b",label="Interpolated ATM midpoint IV")
    ax.fill_between(x,z["ATM_Bid_IV_Pct"],z["ATM_Ask_IV_Pct"],alpha=.2,color="#087e8b",label="Interpolated bid–ask band")
    ax.set_xlabel("Elapsed calendar days to expiry"); ax.set_ylabel("Annualised ATM implied volatility (%)")
    ax.set_title(f"SPXW ATM IV term structure | {ts:%d %b %Y %H:%M} UTC\nQuotes interpolated at each forward, no extrapolation")
    ax.legend(frameon=False)
    fig.savefig(folder/"spx_market_atm_iv_term_structure.png",dpi=180,bbox_inches="tight")
    plt.close(fig)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir",type=Path,default=ROOT/"data"/"processed")
    parser.add_argument("--output-dir",type=Path,default=ROOT/"data"/"processed")
    parser.add_argument("--report-dir",type=Path,default=ROOT/"reports"/"options")
    args=parser.parse_args()
    inp,out=args.input_dir.resolve(),args.output_dir.resolve()
    before={name:sha(inp/name) for name in INPUTS}
    q,p,f,s,meta,snapshot,spot,ts=load(inp)
    print("\nMILESTONE 6C.3 - SPXW MARKET IMPLIED VOLATILITY")
    print(f"Snapshot: {ts} | SPX: {spot:.4f} | candidates: {len(q)}")
    print("Discounted forward Black formula; vendor IV not used in calculation.")
    print("Inverting bid, midpoint and ask - this may take a little time...",flush=True)
    iv=invert_quotes(q)
    summary=smile_summary(iv,f)
    selected=s[["Expiration_Date","Target_Maturity_Days"]].merge(summary,on="Expiration_Date",how="left",validate="one_to_one")
    smile=iv.loc[iv["Smile_Candidate"]].copy()
    sensitivity,detail=short_rate_sensitivity(iv,p,f)
    vendor=vendor_comparison(iv)
    solved=iv.loc[iv["Mid_IV_Status"].eq("Solved")]
    max_error=solved["Mid_Repricing_Absolute_Error"].max()
    if len(iv)!=len(q) or len(selected)!=len(s) or len(solved)==0:
        raise ValueError("IV output reconciliation failed")
    if not np.isfinite(solved["Mid_IV_Pct"]).all() or not np.isfinite(max_error) or max_error>REPRICE_TOL:
        raise ValueError("Solver validation failed")
    if {name:sha(inp/name) for name in INPUTS}!=before:
        raise ValueError("Input data changed during calculation")
    print("\nMidpoint IV solver status (all candidates):")
    print(iv["Mid_IV_Status"].value_counts().to_string())
    print("\nOTM quality screen (preferred OTM quotes):")
    print(iv.loc[iv["Preferred_OTM_Quote"],"Smile_Screen_Status"].value_counts().to_string())
    print(f"Quality screen: vega >= {VEGA_MIN} points per 1pp; finite IV band <= {IV_BAND_MAX_PP} pp; tight spread <= {TIGHT_SPREAD_PCT}%.")
    print("\nSelected maturity IV smiles (all volatilities in percent, skew in pp):")
    cols=["Target_Maturity_Days","Expiration_Date","Days_To_Expiration","OTM_Quotes","Smile_Candidates",
          "Tight_Smile_Candidates","ATM_IV_Pct","ATM_Bid_IV_Pct","ATM_Ask_IV_Pct","Tight_ATM_IV_Pct",
          "Put_25Delta_IV_Pct","Call_25Delta_IV_Pct","Put_Minus_Call_25Delta_IV_PP",
          "M95_IV_Pct","M105_IV_Pct","M95_Minus_M105_IV_PP"]
    print(selected[cols].to_string(index=False,float_format=lambda x:f"{x:.4f}"))
    print("\nAll maturities - ATM term structure:")
    cols=["Expiration_Date","Days_To_Expiration","Smile_Candidates","ATM_IV_Pct",
          "Put_Minus_Call_25Delta_IV_PP","Median_IV_Band_PP"]
    print(summary[cols].to_string(index=False,float_format=lambda x:f"{x:.4f}"))
    print("\nShort-maturity rate anchor sensitivity (parity-implied ~30D rate, not external market rate):")
    print(sensitivity.to_string(index=False,float_format=lambda x:f"{x:.5f}") if not sensitivity.empty else "Not estimated")
    print("\nVendor IV comparison (unit hypothesis diagnostic; not source of model IV):")
    print(vendor.to_string(index=False,float_format=lambda x:f"{x:.6f}"))
    validation={
        "Candidate_Quotes":len(q),"Mid_IV_Solved":len(solved),
        "Preferred_OTM_Quotes":int(iv["Preferred_OTM_Quote"].sum()),
        "Smile_Candidates":len(smile),"Tight_Smile_Candidates":int(iv["Tight_Smile_Candidate"].sum()),
        "Expiration_Dates":len(summary),"ATM_IV_Estimated_Maturities":int(summary["ATM_IV_Pct"].notna().sum()),
        "Selected_Maturities":len(selected),"Selected_ATM_IV_Estimated":int(selected["ATM_IV_Pct"].notna().sum()),
        "Selected_25Delta_Skew_Estimated":int(selected["Put_Minus_Call_25Delta_IV_PP"].notna().sum()),
        "Short_Rate_Sensitivity_Maturities":len(sensitivity),
        "Max_Mid_Repricing_Error":max_error,"Input_Hashes_Unchanged":True,
        "Quote_Freshness_Verified":bool(boolean(meta["Quote_Freshness_Verified"],"metadata freshness").iloc[0]),
        "Global_No_Arbitrage_Certified":False,"Vendor_IV_Used_In_Pricing":False,
    }
    print("\nFinal IV validation:")
    for k,v in validation.items():
        print(f"{k}: {v}")
    tables={
        "option_market_implied_volatility.csv":iv,
        "option_market_iv_smile_points.csv":smile,
        "option_market_iv_maturity_summary.csv":summary,
        "option_market_iv_selected_summary.csv":selected,
        "option_market_iv_short_rate_sensitivity.csv":sensitivity,
        "option_market_iv_short_rate_quote_details.csv":detail,
        "option_market_iv_vendor_comparison.csv":vendor,
        "option_market_iv_validation.csv":pd.DataFrame([validation]),
    }
    out.mkdir(parents=True,exist_ok=True)
    for name,df in tables.items():
        dest=out/name
        temp=dest.with_suffix(".csv.tmp")
        df.to_csv(temp,index=False)
        temp.replace(dest)
    plots(iv,summary,selected,args.report_dir.resolve(),ts)
    print(f"\nSaved {len(tables)} derived CSVs and two charts.")
    print("Unsmoothed OTM quotes only; next stage: constrained price/surface fitting and global arbitrage checks.")


if __name__=="__main__":
    main()

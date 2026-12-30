"""Milestone 6C.6 — SPXW market-implied tail risk and moment bounds.

Uses the 6C.5 piecewise-constant density and boundary tail masses/moments.
No invented tails, empirical return forecasts, or probability renormalisation.
The loss is 100*(1-S_T / snapshot spot), in percent of the snapshot spot.
VaR convention: loss at the generalized-inverse lower return quantile;
ES integrates the worst p probability, including fractional boundary atoms.
Quantile/ES estimates and bounds are conditional on the fitted surface and
deterministic discounting/carry; they are not sampling confidence intervals.
"""
from __future__ import annotations
import argparse
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
KEY = ["Snapshot_ID", "Expiration_Date"]
INPUTS = [
    "option_risk_neutral_density_segments.csv",
    "option_risk_neutral_distribution_summary.csv",
    "option_risk_neutral_quantiles.csv",
    "option_risk_neutral_selected_summary.csv",
    "option_risk_neutral_validation.csv",
    "option_chain_metadata.csv",
]
MOMENT_TOL = 1e-7  # Match the 6C.5 feasibility diagnostic.
MASS_TOL = 1e-8
ZERO_MASS_REVIEW = 1e-10
TAIL_LEVELS = (0.10, 0.05, 0.01)
THRESHOLDS = (-50, -40, -30, -20, -15, -10, -5, -2, 0, 2, 5, 10, 15, 20, 30, 40, 50)


def require(condition, message):
    if not bool(condition):
        raise ValueError(message)


def close(a, b, label, atol=MASS_TOL):
    require(np.allclose(a, b, atol=atol, rtol=0, equal_nan=False), label)


def flag(value):
    return str(value).strip().lower() in ("true", "1", "1.0")


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def cdf_quantile(x, cdf, p):
    if not cdf[0] + 1e-12 < p < cdf[-1] - 1e-12:
        return np.nan
    i = int(np.searchsorted(cdf, p, side="left"))
    return float(x[i-1] + (x[i]-x[i-1])*(p-cdf[i-1])/(cdf[i]-cdf[i-1]))


def boundary_audit(a, b, pl, pr, ml, mr, mi):
    """Reproduce 6C.5's marginal tail checks, with explicit failure reasons."""
    reasons = []
    if ml < -MOMENT_TOL:
        reasons.append("Negative left first moment")
    if ml > a*pl + MOMENT_TOL:
        reasons.append("Left first moment exceeds support maximum")
    if mr < b*pr - MOMENT_TOL:
        reasons.append("Right first moment below support minimum")
    if pl <= ZERO_MASS_REVIEW and abs(ml) > MOMENT_TOL:
        reasons.append("Near-zero left mass with nonzero first moment")
    if pr <= ZERO_MASS_REVIEW and abs(mr) > MOMENT_TOL:
        reasons.append("Near-zero right mass with nonzero first moment")
    if abs(ml+mi+mr-1) > MOMENT_TOL:
        reasons.append("Combined first moment differs from one")
    return reasons


def reconstruct(g, m):
    """Check segment geometry, CDF, mass, moments and price boundaries."""
    g = g.sort_values("Left_Strike_To_Forward").reset_index(drop=True)
    a = g.Left_Strike_To_Forward.to_numpy(float)
    b = g.Right_Strike_To_Forward.to_numpy(float)
    l = g.Left_CDF.to_numpy(float)
    r = g.Right_CDF.to_numpy(float)
    mass = g.Probability_Mass.to_numpy(float)
    require(len(g) > 0 and np.isfinite(np.r_[a,b,l,r,mass]).all(), "Invalid density segments")
    require((a > 0).all() and (b > a).all() and (mass >= 0).all(), "Invalid geometry or mass")
    require((l >= -MASS_TOL).all() and (r <= 1+MASS_TOL).all(), "CDF out of range")
    close(a[1:], b[:-1], "Strike discontinuity", 1e-12)
    close(l[1:], r[:-1], "CDF discontinuity", 1e-12)
    close(r-l, mass, "Segment mass mismatch", 1e-12)
    close(g.Normalized_Density*(b-a), mass, "Density reconciliation failed", 1e-12)
    cl = g.Left_Normalized_Call.to_numpy(float)
    cr = g.Right_Normalized_Call.to_numpy(float)
    close(cl[1:], cr[:-1], "Call discontinuity")
    close(cr-cl, (b-a)*(l+r-2)/2, "Call/CDF derivative mismatch")
    x = np.r_[a[0],b]
    cdf = np.r_[l[0],r]
    require((np.diff(cdf)>=0).all(), "Non-monotone CDF")
    pl,pr = float(cdf[0]),float(1-cdf[-1])
    require(0<=pl<=1 and 0<=pr<=1,"Invalid tail mass")
    mi = float(np.sum(mass*(a+b)/2))
    ml = float(1-cl[0]+x[0]*(pl-1))
    mr = float(cr[-1]+x[-1]*pr)
    close([pl,mass.sum(),pr], np.array([m.Left_Tail_Mass_Pct,m.Observed_Support_Mass_Pct,
                                      m.Right_Tail_Mass_Pct])/100, "Summary mass mismatch")
    close(pl+mass.sum()+pr,1,"Mass conservation failed")
    close([ml,mi,mr], [m.Left_Tail_Normalized_First_Moment,m.Observed_Normalized_First_Moment,
                        m.Right_Tail_Normalized_First_Moment],"Summary first moments mismatch")
    close([x[0],x[-1]],[m.Observed_Min_Strike_To_Forward,m.Observed_Max_Strike_To_Forward],
          "Summary support mismatch")
    require(len(g)==int(m.Segment_Count),"Segment count mismatch")
    for field in ("Forward_Price","Discount_Factor","Spot_Price","Time_To_Expiration_Years","Days_To_Expiration"):
        close(g[field],float(m[field]),"Metadata mismatch: "+field)
    reasons = boundary_audit(x[0],x[-1],pl,pr,ml,mr,mi)
    require((not reasons)==flag(m.Tail_Moment_Compatible_Within_Tolerance),
            "6C.5 tail feasibility flag not reproduced")
    # Clamp only tolerable round-off to mathematically admissible marginal moments.
    # Review cases are *never* repaired. These are not refits of the surface.
    ml_used = float(np.clip(ml,0,x[0]*pl)) if not reasons else np.nan
    mr_used = float(max(mr,x[-1]*pr)) if not reasons else np.nan
    if not reasons and pr==0:
        mr_used=0.
    error = abs(ml_used+mi+mr_used-1) if not reasons else np.nan
    require(bool(reasons) or error<=3*MOMENT_TOL,"Moment clipping changed the mean materially")
    return dict(x=x,cdf=cdf,mass=mass,cl=cl,cr=cr,pl=pl,pr=pr,ml=ml,mr=mr,mi=mi,
                ml_used=ml_used,mr_used=mr_used,reasons=reasons,used_mean_error=error)


def probability_bounds(z, t):
    """Bounds for P(X <= t), inclusive; no assumption about tail shape.

    The endpoints may contain atoms. Left tail is [0,a]; right tail [b,infinity).
    At b the fitted left derivative identifies P(X<b), not P(X<=b).
    Markov/moment bounds are closed conservative bounds (possibly infimum/
    supremum, rather than attained extrema at an atom).
    """
    x,cdf,pl,pr = z["x"],z["cdf"],z["pl"],z["pr"]
    a,b=x[0],x[-1]
    if z["reasons"]:
        return np.nan,np.nan,"Withheld: boundary review"
    ml,mr=z["ml_used"],z["mr_used"]
    if t<0:
        return 0.,0.,"Nonnegative index support"
    if t<a:
        if pl == 0:
            return 0.,0.,"Zero left tail mass"
        if ml == 0:
            return pl,pl,"Left tail at zero"
        lower=max(0.,pl-ml/t) if t>0 else 0.
        upper=min(pl,max(0.,(a*pl-ml)/(a-t)))
        return lower,upper,"Left-tail support and first moment"
    if t<b:
        p=float(np.interp(t,x,cdf))
        return p,p,"Observed support"
    if pr==0 or mr==b*pr:
        return 1.,1.,"Right-tail mass zero or at endpoint"
    if t==b:
        return 1-pr,1.,"Right boundary: possible atom"
    upper_exceed=min(pr,max(0.,(mr-b*pr)/(t-b)))
    return 1-upper_exceed,1.,"Right-tail first moment; no finite upper support"


def downside_bounds(z, p):
    """Return bounds for lower X quantile and mean of worst p probability.

    For a quantile strictly inside observed support the lower partial mean
    uses the known left-tail first moment plus exact segment integration.
    For a quantile within the left tail, constrain the unknown shape by its
    mass, first moment and bounded support [0,a].
    """
    x,cdf,pl = z["x"],z["cdf"],z["pl"]
    q=cdf_quantile(x,cdf,p)
    nan=(np.nan,)*4
    if z["reasons"]:
        return (*nan,q,"Withheld: boundary review",np.nan)
    ml=z["ml_used"]
    if np.isfinite(q):
        a,b=x[:-1],x[1:]
        upper=np.clip(q,a,b)
        fraction=(upper-a)/(b-a)
        partial_mass=z["mass"]*fraction
        partial_moment=float(np.sum(partial_mass*(a+upper)/2))
        close(pl+partial_mass.sum(),p,"Quantile probability does not reconcile",1e-9)
        mean=(ml+partial_moment)/p
        # Independent put-payoff identity: lower moment = p*q - E[(q-X)+].
        i=int(np.searchsorted(x,q,side="right")-1)
        h=q-x[i]
        slope=cdf[i]-1
        density=z["mass"][i]/(x[i+1]-x[i])
        call=z["cl"][i]+slope*h+0.5*density*h*h
        via_put=(p*q-(call+q-1))/p
        identity_error=abs(mean-via_put)
        require(identity_error<=MOMENT_TOL/p,"ES put identity mismatch")
        return q,q,mean,mean,q,"Identified on observed support",identity_error
    if p<=pl+1e-12 and pl>0:
        # When p coincides numerically with pl, the whole left-tail mean is known.
        p_eff=min(p,pl)
        mean_lo=max(0.,(ml-(pl-p_eff)*x[0])/p_eff)
        mean_hi=ml/pl
        q_lo=mean_lo
        q_hi=min(x[0],ml/(pl-p_eff)) if pl-p_eff>1e-12 else x[0]
        return q_lo,q_hi,mean_lo,mean_hi,q,"Bounded by left-tail mass and mean",np.nan
    # For the selected confidence levels this should not occur in the
    # actual snapshot, but no unknown right-tail partial integral is fabricated.
    return (*nan,q,"Unresolved: quantile at/in upper tail",np.nan)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--input-dir",type=Path,default=ROOT/"data"/"processed")
    ap.add_argument("--output-dir",type=Path,default=ROOT/"data"/"processed")
    ap.add_argument("--report-dir",type=Path,default=ROOT/"reports"/"options")
    args=ap.parse_args()
    paths=[args.input_dir/name for name in INPUTS]
    hashes={p:sha(p) for p in paths}
    seg,summary,quantiles,selected,validation,meta=[pd.read_csv(p,dtype={"Snapshot_ID":str}) for p in paths]
    require(len(validation)==len(meta)==1,"Expected a single validation row and metadata row")
    v=validation.iloc[0]
    require(flag(v.Input_Hashes_Unchanged) and flag(v.Calendar_Consistent_Checked_Overlaps),
            "6C.5 input or calendar validation not passed")
    require(not flag(v.Tail_Extrapolation) and not flag(v.Observed_Mass_Renormalized),"Unexpected tail treatment")
    require(len(seg)==int(v.Density_Segments) and len(summary)==int(v.Fitted_Maturities)
            and len(quantiles)==int(v.Quantile_Requests) and len(selected)==int(v.Selected_Maturities),
            "6C.5 output counts do not match")
    for t in (seg,summary,quantiles,selected):
        require(t[KEY].notna().all().all(),"Missing snapshot or maturity")
        t["Expiration_Date"]=pd.to_datetime(t.Expiration_Date,errors="raise").dt.strftime("%Y-%m-%d")
        require(t.Snapshot_ID.nunique()==1 and t.Snapshot_ID.iloc[0]==summary.Snapshot_ID.iloc[0],
                "Snapshot identity mismatch")
    require(not summary.duplicated(KEY).any() and not selected.duplicated(KEY).any()
            and not selected.Target_Maturity_Days.duplicated().any()
            and not quantiles.duplicated(KEY+["Quantile_Level_Pct"]).any(),"Duplicate observation")
    require(set(seg[KEY].itertuples(index=False,name=None))==set(summary[KEY].itertuples(index=False,name=None))
            ==set(quantiles[KEY].itertuples(index=False,name=None)),"Maturity sets do not match")
    require(set(selected[KEY].itertuples(index=False,name=None))<=set(summary[KEY].itertuples(index=False,name=None)),
            "Selected maturity absent")
    spot=float(meta.Spot_Price.iloc[0])
    require(np.isfinite(spot) and spot>0,"Invalid spot")
    close(summary.Spot_Price,spot,"Snapshot spot mismatch")
    timestamp=pd.to_datetime(meta.Snapshot_Timestamp_UTC.iloc[0],utc=True)
    print("MILESTONE 6C.6 - SPXW MARKET-IMPLIED TAIL RISK")
    print(f"Snapshot: {timestamp} | SPX: {spot:.4f} | maturities: {len(summary)}")
    print("Risk-neutral loss relative to snapshot SPX spot. Bounds conditional on fitted surface.")
    print("No physical risk forecasts, tail extrapolation or renormalisation.")
    gs=seg.groupby(KEY,sort=False)
    qs=quantiles.groupby(KEY,sort=False)
    audits=[];risk=[];probs=[]
    for _,m in summary.sort_values("Days_To_Expiration").iterrows():
        key=tuple(m[k] for k in KEY)
        z=reconstruct(gs.get_group(key),m)
        x,cdf=z["x"],z["cdf"]
        F,T,iv=float(m.Forward_Price),float(m.Time_To_Expiration_Years),float(m.Fitted_ATM_IV_Pct)
        require(np.isfinite([F,T]).all() and F>0 and T>0,"Invalid forward or maturity")
        scale=100*F/spot
        sd=iv/100*np.sqrt(T)
        benchmark=np.isfinite(sd) and sd>0
        base=dict(Snapshot_ID=m.Snapshot_ID,Expiration_Date=m.Expiration_Date,
                  Days_To_Expiration=int(m.Days_To_Expiration),Time_To_Expiration_Years=T,
                  Spot_Price=spot,Forward_Price=F)
        audits.append(dict(**base,Tail_Moment_Compatible=not z["reasons"],
            Review_Reason="; ".join(z["reasons"]) or "Passed",
            Left_Tail_Mass_Pct=100*z["pl"],Right_Tail_Mass_Pct=100*z["pr"],
            Left_Normalized_First_Moment=z["ml"],Left_Maximum_First_Moment=x[0]*z["pl"],
            Right_Normalized_First_Moment=z["mr"],Right_Minimum_First_Moment=x[-1]*z["pr"],
            Left_Boundary_Strike_To_Forward=x[0],Right_Boundary_Strike_To_Forward=x[-1],
            Left_Boundary_Call_Normalized=z["cl"][0],Right_Boundary_Call_Normalized=z["cr"][-1],
            Raw_First_Moment_Error=abs(z["ml"]+z["mi"]+z["mr"]-1),
            Left_Moment_Adjustment=abs(z["ml"]-z["ml_used"]),
            Right_Moment_Adjustment=abs(z["mr"]-z["mr_used"]),
            Adjusted_First_Moment_Error=z["used_mean_error"]))
        q_saved=qs.get_group(key)
        for p in TAIL_LEVELS:
            ql,qh,meanlo,meanhi,q,status,identity_error=downside_bounds(z,p)
            prior=q_saved[np.isclose(q_saved.Quantile_Level_Pct,100*p,atol=1e-9,rtol=0)]
            require(len(prior)==1,"Missing or duplicate 6C.5 quantile")
            expected=prior.Quantile_Strike_To_Forward.iloc[0]
            require((pd.isna(expected) and pd.isna(q)) or
                    (np.isfinite(expected) and np.isfinite(q) and abs(expected-q)<1e-8),
                    "6C.5 quantile reconciliation failed")
            varlo,varhi=100-scale*qh,100-scale*ql
            eslo,eshi=100-scale*meanhi,100-scale*meanlo
            if np.isfinite(varlo):
                require(varlo<=varhi+1e-8 and eslo<=eshi+1e-8 and eshi+1e-8>=varlo,
                        "Risk bound ordering violated")
                if status=="Identified on observed support":
                    require(eslo+1e-8>=varlo,"ES below VaR")
            var_bs=100-scale*np.exp(-sd*sd/2+sd*norm.ppf(p)) if benchmark else np.nan
            es_bs=100-scale*norm.cdf(norm.ppf(p)-sd)/p if benchmark else np.nan
            risk.append(dict(**base,Confidence_Pct=round(100*(1-p),8),Lower_Probability_Pct=100*p,
                 Risk_Status=status,Local_Fitted_VaR_Loss_Pct=100-scale*q,
                 VaR_Lower_Loss_Pct=varlo,VaR_Upper_Loss_Pct=varhi,
                 Expected_Shortfall_Lower_Loss_Pct=eslo,Expected_Shortfall_Upper_Loss_Pct=eshi,
                 ATM_Lognormal_VaR_Loss_Pct=var_bs,ATM_Lognormal_ES_Loss_Pct=es_bs,
                 ES_Put_Identity_Error_Normalized=identity_error))
        for ret in THRESHOLDS:
            y=(100+ret)/scale
            lo,hi,status=probability_bounds(z,y)
            if np.isfinite(lo):
                require(-1e-10<=lo<=hi+1e-10 and hi<=1+1e-10,"Invalid probability bounds")
            local=float(np.interp(y,x,cdf)) if x[0]<=y<x[-1] else np.nan
            pb=norm.cdf((np.log(y)+sd*sd/2)/sd) if benchmark else np.nan
            probs.append(dict(**base,Spot_Return_Threshold_Pct=ret,
                Probability_At_Or_Below_Lower_Pct=100*lo,Probability_At_Or_Below_Upper_Pct=100*hi,
                Probability_Above_Lower_Pct=100*(1-hi),Probability_Above_Upper_Pct=100*(1-lo),
                Local_Fitted_CDF_Pct=100*local,ATM_Lognormal_CDF_Pct=100*pb,
                Probability_Status=status))
    audit=pd.DataFrame(audits); risk=pd.DataFrame(risk); probs=pd.DataFrame(probs)
    passed=int(audit.Tail_Moment_Compatible.sum())
    require(passed==int(v.Tail_Moment_Compatible_Maturities),"Boundary status count mismatch")
    sel=selected[KEY+["Target_Maturity_Days"]]
    sr=sel.merge(risk,on=KEY,validate="one_to_many").sort_values(["Target_Maturity_Days","Confidence_Pct"])
    sp=sel.merge(probs,on=KEY,validate="one_to_many").sort_values(["Target_Maturity_Days","Spot_Return_Threshold_Pct"])
    print("\nBoundary-moment audit — review cases:")
    review=audit.loc[~audit.Tail_Moment_Compatible,["Expiration_Date","Days_To_Expiration","Review_Reason",
            "Left_Tail_Mass_Pct","Left_Normalized_First_Moment","Right_Tail_Mass_Pct",
            "Right_Normalized_First_Moment","Right_Boundary_Call_Normalized"]]
    print(review.to_string(index=False,float_format=lambda a:f"{a:.12g}") if len(review) else "None")
    print("\nSelected downside risk (% loss from snapshot spot):")
    fields=["Target_Maturity_Days","Expiration_Date","Confidence_Pct","VaR_Lower_Loss_Pct",
            "VaR_Upper_Loss_Pct","Expected_Shortfall_Lower_Loss_Pct","Expected_Shortfall_Upper_Loss_Pct",
            "ATM_Lognormal_VaR_Loss_Pct","ATM_Lognormal_ES_Loss_Pct","Risk_Status"]
    print(sr[fields].to_string(index=False,float_format=lambda a:f"{a:.5f}"))
    print("\nSelected downside threshold probabilities (%):")
    fields=["Target_Maturity_Days","Spot_Return_Threshold_Pct","Probability_At_Or_Below_Lower_Pct",
            "Probability_At_Or_Below_Upper_Pct","ATM_Lognormal_CDF_Pct","Probability_Status"]
    print(sp[sp.Spot_Return_Threshold_Pct.isin([-20,-10,-5])][fields].to_string(index=False,float_format=lambda a:f"{a:.5f}"))
    print("\nRisk measure status by confidence:")
    print(pd.crosstab(risk.Confidence_Pct,risk.Risk_Status).to_string())
    print("\nProbability bounds status:")
    print(probs.Probability_Status.value_counts().to_string())
    require(all(sha(p)==h for p,h in hashes.items()),"Input files changed")
    result=dict(Maturities=len(summary),Selected_Maturities=len(selected),
        Boundary_Moment_Compatible_Maturities=passed,Boundary_Moment_Review_Maturities=len(summary)-passed,
        Risk_Requests=len(risk),Identified_Risk_Requests=int(risk.Risk_Status.eq("Identified on observed support").sum()),
        Bounded_Left_Tail_Risk_Requests=int(risk.Risk_Status.eq("Bounded by left-tail mass and mean").sum()),
        Withheld_Risk_Requests=int(risk.Risk_Status.str.startswith("Withheld").sum()),
        Other_Unresolved_Risk_Requests=int(risk.Risk_Status.str.startswith("Unresolved").sum()),
        Probability_Requests=len(probs),Withheld_Probability_Requests=int(probs.Probability_Status.str.startswith("Withheld").sum()),
        Max_ES_Put_Identity_Error_Normalized=risk.ES_Put_Identity_Error_Normalized.max(),
        Max_Admissible_Left_Moment_Adjustment=audit.Left_Moment_Adjustment.max(),
        Max_Admissible_Right_Moment_Adjustment=audit.Right_Moment_Adjustment.max(),
        Max_Adjusted_First_Moment_Error=audit.Adjusted_First_Moment_Error.max(),
        Input_Hashes_Unchanged=True,Quote_Freshness_Verified=flag(meta.Quote_Freshness_Verified.iloc[0]),
        Risk_Neutral_Not_Physical=True,Tail_Extrapolation=False,Observed_Mass_Renormalized=False,
        Global_No_Arbitrage_Certified=False)
    print("\nFinal tail-risk validation:")
    for k,value in result.items():
        print(f"{k}: {value}")
    tables={"option_tail_moment_audit.csv":audit,
        "option_tail_risk_by_maturity.csv":risk,"option_tail_probability_bounds.csv":probs,
        "option_tail_risk_selected.csv":sr,"option_tail_probability_selected.csv":sp,
        "option_tail_risk_validation.csv":pd.DataFrame([result])}
    args.output_dir.mkdir(parents=True,exist_ok=True)
    for name,table in tables.items():
        dest=args.output_dir/name
        require(dest.resolve() not in [p.resolve() for p in paths],"Cannot overwrite input")
        tmp=dest.with_suffix(".csv.tmp");table.to_csv(tmp,index=False);tmp.replace(dest)
    args.report_dir.mkdir(parents=True,exist_ok=True)
    plot_selected(sr,sp,args.report_dir,timestamp)
    require(all(sha(p)==h for p,h in hashes.items()),"Input changed during output")
    print("\nSaved 6 derived CSVs and 2 charts. Original 6C.5 datasets preserved.")
    if len(review):
        print("REVIEW: incompatible maturities withheld from full-distribution inference; no surface refit performed.")


def plot_selected(sr,sp,folder,timestamp):
    label=timestamp.strftime("%Y-%m-%d %H:%M UTC")
    fig,axes=plt.subplots(1,2,figsize=(12,5),sharex=True)
    for ax,confidence in zip(axes,(95.,99.)):
        d=sr[sr.Confidence_Pct.eq(confidence)].sort_values("Target_Maturity_Days")
        t=d.Target_Maturity_Days.to_numpy(float)
        for lo,hi,bench,color,name in [
                ("VaR_Lower_Loss_Pct","VaR_Upper_Loss_Pct","ATM_Lognormal_VaR_Loss_Pct","#31688e","VaR"),
                ("Expected_Shortfall_Lower_Loss_Pct","Expected_Shortfall_Upper_Loss_Pct","ATM_Lognormal_ES_Loss_Pct","#b65f30","ES")]:
            lower=d[lo].to_numpy(float);upper=d[hi].to_numpy(float)
            ax.fill_between(t,lower,upper,color=color,alpha=.2)
            ax.plot(t,lower,"o-",color=color,label=f"Fitted {name} lower")
            ax.plot(t,upper,":",color=color,label=f"Fitted {name} upper")
            ax.plot(t,d[bench],"--",color=color,alpha=.75,label=f"ATM lognormal {name}")
        ax.set(title=f"{int(confidence)}% confidence",xlabel="Target maturity (days)",ylabel="Loss (% of snapshot spot)")
        ax.grid(alpha=.2);ax.legend(fontsize=8)
    fig.suptitle(f"SPXW model-implied downside risk | {label}")
    fig.tight_layout();fig.savefig(folder/"spx_market_implied_tail_risk.png",dpi=160);plt.close(fig)
    fig,ax=plt.subplots(figsize=(9,5.5))
    for ret,color in [(-5,"#31688e"),(-10,"#d38946"),(-20,"#ad4265")]:
        d=sp[sp.Spot_Return_Threshold_Pct.eq(ret)].sort_values("Target_Maturity_Days")
        t=d.Target_Maturity_Days.to_numpy(float)
        lo=d.Probability_At_Or_Below_Lower_Pct.to_numpy(float)
        hi=d.Probability_At_Or_Below_Upper_Pct.to_numpy(float)
        ax.fill_between(t,lo,hi,color=color,alpha=.18)
        ax.plot(t,lo,"o-",color=color,label=f"Return ≤ {ret}%: lower")
        ax.plot(t,hi,":",color=color,label=f"Return ≤ {ret}%: upper")
        ax.plot(t,d.ATM_Lognormal_CDF_Pct,"--",color=color,alpha=.7,label="ATM lognormal")
    ax.set(title=f"SPXW downside probability bounds | {label}",xlabel="Target maturity (days)",
           ylabel="Risk-neutral probability (%)",ylim=(0,None))
    ax.grid(alpha=.2);ax.legend(fontsize=8,ncol=2);fig.tight_layout()
    fig.savefig(folder/"spx_market_implied_probability_bounds.png",dpi=160);plt.close(fig)


if __name__=="__main__":
    main()

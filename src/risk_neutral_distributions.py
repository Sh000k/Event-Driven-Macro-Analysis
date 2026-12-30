"""Milestone 6C.5: observed-support SPXW risk-neutral distributions.

Extract exact segment masses, CDFs and quantiles from the C1 piecewise-quadratic
normalized-call fit of Milestone 6C.4. X = terminal SPX / expiry forward.
Unobserved tails are retained as missing-support mass, not extrapolated.
The constant-ATM-volatility lognormal is a comparison, not a fitted tail model.
With deterministic discounting the expiry-forward measure is risk-neutral.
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
from scipy.stats import norm

ROOT = Path(__file__).resolve().parent.parent
INPUTS = (
    "option_surface_quadratic_segments.csv",
    "option_surface_fitted_knots.csv",
    "option_surface_maturity_summary.csv",
    "option_surface_selected_summary.csv",
    "option_surface_validation.csv",
    "option_chain_metadata.csv",
)
KEY = ["Snapshot_ID", "Expiration_Date"]
LEVELS = np.array([1, 5, 10, 25, 50, 75, 90, 95, 99]) / 100
SLOPE_TOL = 1e-8
RECON_TOL = 1e-8
MOMENT_TOL = 1e-7


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def flag(value):
    return str(value).strip().lower() in ("true", "1", "1.0")


def require(condition, message):
    if not bool(condition):
        raise ValueError(message)


def close(a, b, label, atol=RECON_TOL, rtol=0):
    require(np.allclose(a, b, atol=atol, rtol=rtol), label)


def reconstruct(g, k, m):
    """Reconcile the serialized segments with their fitted knot values."""
    g = g.sort_values("Left_Strike_To_Forward").reset_index(drop=True).copy()
    k = k.sort_values("Strike_To_Forward").reset_index(drop=True)
    require(len(g) >= 1 and len(k) == len(g) + 1, "Segment/knot count mismatch")
    a = g.Left_Strike_To_Forward.to_numpy(float)
    b = g.Right_Strike_To_Forward.to_numpy(float)
    dx = b - a
    l = g.Left_Normalized_Call_Slope.to_numpy(float)
    r = g.Right_Normalized_Call_Slope.to_numpy(float)
    cl = g.Left_Normalized_Call.to_numpy(float)
    cr = g.Right_Normalized_Call.to_numpy(float)
    require(np.isfinite(np.r_[a, b, l, r, cl, cr]).all(), "Non-finite segment values")
    require((dx > 0).all() and (a > 0).all(), "Invalid strike interval")
    close(a[1:], b[:-1], "Strike gaps/overlaps", atol=1e-12)
    close(l[1:], r[:-1], "Slope discontinuity")
    close(cl[1:], cr[:-1], "Price discontinuity")
    x = np.r_[a[0], b]
    s = np.r_[l[0], r]
    c = np.r_[cl[0], cr]
    close(x, k.Strike_To_Forward, "Strike/knot mismatch")
    close(s, k.Fitted_Normalized_Call_Slope, "Slope/knot mismatch")
    close(c, k.Fitted_Normalized_Call, "Call/knot mismatch")
    close(np.diff(c), dx * (l + r) / 2, "Quadratic continuity mismatch")
    close(r-l, g.Segment_Probability_Mass, "Stored segment mass mismatch")
    close((r-l)/dx, g.Normalized_Density_Constant, "Stored density mismatch", atol=1e-8, rtol=1e-9)
    F, D, T = [float(m[name]) for name in
               ("Forward_Price", "Discount_Factor", "Time_To_Expiration_Years")]
    require(np.isfinite([F, D, T]).all() and min(F,D,T)>0, "Invalid forward, discount or time")
    for field, value in (("Forward_Price", F), ("Discount_Factor", D),
                         ("Time_To_Expiration_Years", T), ("Days_To_Expiration", m.Days_To_Expiration)):
        close(g[field], value, "Segment metadata mismatch: "+field)
        close(k[field], value, "Knot metadata mismatch: "+field)
    close(a*F, g.Left_Strike, "Left strike mismatch", atol=1e-6)
    close(b*F, g.Right_Strike, "Right strike mismatch", atol=1e-6)
    close(x*F, k.Strike_Price, "Knot strike mismatch", atol=1e-6)
    close([x[0], x[-1]], [m.Observed_Min_Strike_To_Forward, m.Observed_Max_Strike_To_Forward],
          "Maturity support mismatch")
    close(s[-1]-s[0], m.Observed_Support_Probability_Mass, "Maturity mass mismatch")
    require(len(k) == int(m.Fitted_Quote_Nodes), "Maturity node count mismatch")
    require((c >= np.maximum(1-x,0)-RECON_TOL).all() and (c<=1+RECON_TOL).all(),
            "Normalized call bounds violated")
    require(c[0]-x[0]*s[0] <= 1+RECON_TOL, "Left tangent exceeds normalized spot")
    # Only repair solver-scale floating-point noise; reject material nonconvexity.
    require(s.min()>=-1-SLOPE_TOL and s.max()<=SLOPE_TOL and
            np.diff(s).min()>=-SLOPE_TOL, "Material slope violation")
    repaired = np.maximum.accumulate(np.clip(s, -1., 0.))
    correction = np.abs(repaired-s)
    require(correction.max()<=SLOPE_TOL, "Slope correction exceeds tolerance")
    return g, x, c, s, repaired, correction


def quantile_inside(x, cdf, p):
    # Strictly interior CDF levels avoid inventing boundary/tail quantiles.
    if p <= cdf[0]+1e-12:
        return np.nan, "Lower tail or boundary"
    if p >= cdf[-1]-1e-12:
        return np.nan, "Upper tail or boundary"
    i = int(np.searchsorted(cdf, p, side="left"))
    require(0 < i < len(x) and cdf[i]>cdf[i-1], "Invalid quantile interval")
    return x[i-1] + (x[i]-x[i-1])*(p-cdf[i-1])/(cdf[i]-cdf[i-1]), "Observed support"


def cdf_inside(x, cdf, y):
    return float(np.interp(y,x,cdf)) if x[0] <= y <= x[-1] else np.nan


def describe(g, k, m, spot):
    g,x,c,raw,s,correction = reconstruct(g,k,m)
    a,b = x[:-1],x[1:]
    mass = np.diff(s)
    cdf = 1+s
    F,D,T,iv = [float(m[name]) for name in
               ("Forward_Price","Discount_Factor","Time_To_Expiration_Years","Fitted_ATM_IV_Pct")]
    scale=100*F/spot
    to_return=lambda y: scale*y-100
    density=mass/(b-a)
    p_left=float(cdf[0]); p_right=float(-s[-1]); p_inside=float(mass.sum())
    first_inside=float(np.sum(mass*(a+b)/2))
    second_inside=float(np.sum(mass*(a*a+a*b+b*b)/3))
    # Tail first moments implied by boundary call prices and one-sided slopes.
    # Any possible probability at a support endpoint is allocated to its tail.
    first_left=float(1-c[0]+x[0]*s[0])
    first_right=float(c[-1]-x[-1]*s[-1])
    total_error=abs(p_left+p_inside+p_right-1)
    moment_error=abs(first_left+first_inside+first_right-1)
    compatible=(first_left>=-MOMENT_TOL and first_left<=x[0]*p_left+MOMENT_TOL
                and first_right>=x[-1]*p_right-MOMENT_TOL
                and (p_left>1e-10 or abs(first_left)<=MOMENT_TOL)
                and (p_right>1e-10 or abs(first_right)<=MOMENT_TOL)
                and moment_error<=MOMENT_TOL)
    require(total_error<=RECON_TOL and (mass>=0).all(), "Invalid extracted probability mass")
    mean_inside=first_inside/p_inside if p_inside>0 else np.nan
    std_inside=np.sqrt(max(0,second_inside/p_inside-mean_inside**2)) if p_inside>0 else np.nan
    benchmark_ok=np.isfinite(iv) and iv>0
    vol=iv/100*np.sqrt(T) if benchmark_ok else np.nan
    lognormal_cdf=lambda y: norm.cdf((np.log(y)+vol**2/2)/vol) if benchmark_ok else np.nan
    base=dict(Snapshot_ID=m.Snapshot_ID,Expiration_Date=m.Expiration_Date,
              Days_To_Expiration=int(m.Days_To_Expiration),Time_To_Expiration_Years=T,
              Spot_Price=spot,Forward_Price=F,Discount_Factor=D)
    summary=dict(**base,Fitted_ATM_IV_Pct=iv,Observed_Min_Strike_To_Forward=x[0],
                 Observed_Max_Strike_To_Forward=x[-1],Observed_Min_Spot_Return_Pct=to_return(x[0]),
                 Observed_Max_Spot_Return_Pct=to_return(x[-1]),
                 Segment_Count=len(g),Left_Tail_Mass_Pct=100*p_left,
                 Observed_Support_Mass_Pct=100*p_inside,Right_Tail_Mass_Pct=100*p_right,
                 Unobserved_Tail_Mass_Pct=100*(p_left+p_right),
                 Left_Tail_Normalized_First_Moment=first_left,
                 Observed_Normalized_First_Moment=first_inside,
                 Observed_Normalized_Second_Moment=second_inside,
                 Right_Tail_Normalized_First_Moment=first_right,
                 Left_Tail_Conditional_Mean_X=first_left/p_left if p_left>1e-10 else np.nan,
                 Right_Tail_Conditional_Mean_X=first_right/p_right if p_right>1e-10 else np.nan,
                 Observed_Conditional_Mean_Return_Pct=to_return(mean_inside),
                 Observed_Conditional_Std_Return_Pct=scale*std_inside,
                 Probability_Below_Spot_Pct=100*cdf_inside(x,cdf,spot/F),
                 Probability_Below_Forward_Pct=100*cdf_inside(x,cdf,1.),
                 ATM_Lognormal_Left_Tail_Mass_Pct=100*lognormal_cdf(x[0]),
                 ATM_Lognormal_Right_Tail_Mass_Pct=100*(1-lognormal_cdf(x[-1])),
                 Probability_Mass_Error=total_error,Normalized_First_Moment_Error=moment_error,
                 Tail_Moment_Compatible_Within_Tolerance=compatible,
                 Negative_Raw_Mass_Segments=int(np.sum(np.diff(raw)<0)),
                 Slope_Corrections=int(np.sum(correction>0)),
                 Max_Absolute_Slope_Correction=float(correction.max()))
    g["Spot_Price"]=spot
    g["Corrected_Left_Slope"]=s[:-1];g["Corrected_Right_Slope"]=s[1:]
    g["Left_CDF"]=cdf[:-1];g["Right_CDF"]=cdf[1:]
    g["Probability_Mass"]=mass;g["Normalized_Density"]=density
    g["Index_Density_Per_Point"]=density/F;g["Return_Density_Per_PP"]=density/scale
    g["Left_Spot_Return_Pct"]=to_return(a);g["Right_Spot_Return_Pct"]=to_return(b)
    g["Normalized_First_Moment"]=mass*(a+b)/2
    g["Normalized_Second_Moment"]=mass*(a*a+a*b+b*b)/3
    quantiles=[]
    for p in LEVELS:
        q,status=quantile_inside(x,cdf,p)
        benchmark=np.exp(-vol**2/2+vol*norm.ppf(p)) if benchmark_ok else np.nan
        quantiles.append(dict(**base,Quantile_Level_Pct=100*p,Quantile_Status=status,
            Quantile_Strike_To_Forward=q,Quantile_Index_Level=F*q,Quantile_Spot_Return_Pct=to_return(q),
            ATM_Lognormal_Quantile_Strike_To_Forward=benchmark,
            ATM_Lognormal_Quantile_Index_Level=F*benchmark,
            ATM_Lognormal_Quantile_Spot_Return_Pct=to_return(benchmark),
            Fitted_Minus_Lognormal_Return_PP=to_return(q)-to_return(benchmark)))
    grid=[]
    for ret in np.linspace(-30,30,241):
        y=(100+ret)/scale
        fitted=cdf_inside(x,cdf,y)
        grid.append(dict(**base,Spot_Return_Pct=ret,Strike_To_Forward=y,
            Fitted_CDF_Pct=100*fitted,ATM_Lognormal_CDF_Pct=100*lognormal_cdf(y),
            Within_Observed_Support=np.isfinite(fitted)))
    return g,summary,quantiles,grid


def plot_distributions(segments,selected,report,timestamp):
    report.mkdir(parents=True,exist_ok=True)
    n=len(selected)
    fig,axes=plt.subplots(n,1,figsize=(10,2.7*n),squeeze=False)
    fig2,ax2=plt.subplots(figsize=(10,6))
    colors=plt.cm.viridis(np.linspace(.12,.9,n))
    for ax,color,(_,row) in zip(axes[:,0],colors,selected.iterrows()):
        g=segments[segments.Expiration_Date.eq(row.Expiration_Date)].sort_values("Left_Strike_To_Forward")
        ret=np.r_[g.Left_Spot_Return_Pct.iloc[0],g.Right_Spot_Return_Pct]
        cdf=np.r_[g.Left_CDF.iloc[0],g.Right_CDF]
        horizon=f"{int(row.Target_Maturity_Days)}D target ({row.Expiration_Date})"
        ax.stairs(g.Return_Density_Per_PP,ret,color=color,label="Fitted density",lw=1.1)
        sd=row.Fitted_ATM_IV_Pct/100*np.sqrt(row.Time_To_Expiration_Years)
        ratio=row.Forward_Price/row.Spot_Price
        if np.isfinite(sd) and sd>0:
            lo=max(-99.99,100*(ratio*np.exp(-sd**2/2-4*sd)-1))
            hi=100*(ratio*np.exp(-sd**2/2+4*sd)-1)
            rt=np.linspace(lo,hi,800); y=(1+rt/100)/ratio
            pdf=norm.pdf((np.log(y)+sd**2/2)/sd)/(y*sd*100*ratio)
            ax.plot(rt,pdf,"--",color="#555555",lw=1.1,label="ATM lognormal (benchmark)")
            ax.set_xlim(lo,hi)
            central=(ret[:-1]<hi)&(ret[1:]>lo)
            if central.any():
                ax.set_ylim(0,max(g.Return_Density_Per_PP.to_numpy()[central].max(),pdf.max())*1.12)
        ax.set_title(f"{horizon} · observed mass {row.Observed_Support_Mass_Pct:.2f}%",loc="left")
        ax.set_ylabel("Density / return pp")
        ax.grid(alpha=.18);ax.legend(loc="upper right",fontsize=8)
        ax.set_xlabel("Expiry SPX return from snapshot spot (%)")
        ax2.plot(ret,100*cdf,color=color,label=horizon)
        ax2.scatter([ret[0],ret[-1]],[100*cdf[0],100*cdf[-1]],color=color,s=12)
    fig.suptitle(f"SPXW risk-neutral densities | {timestamp}\nCentral view; fitted density only on observed strike support",fontsize=12)
    fig.tight_layout(rect=(0,0,1,.96))
    fig.savefig(report/"spx_risk_neutral_density.png",dpi=160,bbox_inches="tight")
    plt.close(fig)
    ax2.set(xlabel="Expiry SPX return from snapshot spot (%)",ylabel="Cumulative probability (%)",
            title=f"SPXW fitted CDFs | {timestamp}\nCentral view; unobserved tails not completed",xlim=(-25,25),ylim=(0,100))
    ax2.grid(alpha=.2);ax2.legend(fontsize=9)
    fig2.tight_layout()
    fig2.savefig(report/"spx_risk_neutral_cdf.png",dpi=160,bbox_inches="tight")
    plt.close(fig2)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir",type=Path,default=ROOT/"data"/"processed")
    parser.add_argument("--output-dir",type=Path,default=ROOT/"data"/"processed")
    parser.add_argument("--report-dir",type=Path,default=ROOT/"reports"/"options")
    args=parser.parse_args()
    inp,out,report=args.input_dir,args.output_dir,args.report_dir
    paths=[inp/name for name in INPUTS]
    hashes={p:sha(p) for p in paths}
    segments,knots,maturities,selection,validation,meta=[pd.read_csv(p,dtype={"Snapshot_ID":str}) for p in paths]
    require(len(validation)==len(meta)==1,"Expected one validation and metadata row")
    v=validation.iloc[0]
    require(flag(v.Calendar_Consistent_Checked_Overlaps),"Previous calendar validation not passed")
    require(flag(v.Input_Hashes_Unchanged),"Previous surface input integrity check not passed")
    require(not flag(v.Unobserved_Tail_Extrapolation),"Expected observed-only surface")
    require(not flag(v.Selected_Only_Diagnostic),"Run complete 6C.4 surface before distribution extraction")
    require(len(maturities)==int(v.Fitted_Maturities) and len(knots)==int(v.Fitted_Quote_Nodes)
            and len(segments)==int(v.Fitted_Quadratic_Segments),"Previous output counts do not reconcile")
    require(len(selection)==int(v.Selected_Maturities_Fitted)>0,"Selected maturity count mismatch")
    for t in (segments,knots,maturities,selection):
        require(t[KEY].notna().all().all(),"Missing maturity key")
        t["Expiration_Date"]=pd.to_datetime(t.Expiration_Date,errors="raise").dt.strftime("%Y-%m-%d")
        require(t.Snapshot_ID.nunique()==1,"Expected a single snapshot")
        require(t.Snapshot_ID.iloc[0]==maturities.Snapshot_ID.iloc[0],"Snapshot mismatch")
    require(not maturities.duplicated(KEY).any() and not selection.duplicated(KEY).any()
            and not selection.Target_Maturity_Days.duplicated().any(),"Duplicate maturity records")
    require(not knots.duplicated(KEY+["Strike_To_Forward"]).any(),"Duplicate knots")
    required_keys=set(maturities[KEY].itertuples(index=False,name=None))
    for frame in (segments,knots):
        require(set(frame[KEY].itertuples(index=False,name=None))==required_keys,"Maturity coverage mismatch")
    require(set(selection[KEY].itertuples(index=False,name=None))<=required_keys,"Selected maturity missing")
    spot=float(meta.Spot_Price.iloc[0])
    require(np.isfinite(spot) and spot>0,"Invalid spot")
    close(knots.Spot_Price,spot,"Spot mismatch")
    timestamp=pd.to_datetime(meta.Snapshot_Timestamp_UTC.iloc[0],utc=True)
    if "Snapshot_Timestamp_UTC" in knots:
        require(pd.to_datetime(knots.Snapshot_Timestamp_UTC,utc=True).eq(timestamp).all(),"Timestamp mismatch")
    print("MILESTONE 6C.5 - SPXW RISK-NEUTRAL DISTRIBUTIONS")
    print(f"Snapshot: {timestamp} | SPX: {spot:.4f} | {len(segments)} segments | {len(maturities)} maturities")
    print("Risk-neutral, not physical probabilities. No tail extrapolation or renormalisation.")
    sg=segments.groupby(KEY,sort=False);kg=knots.groupby(KEY,sort=False)
    ds=[];ss=[];qq=[];gg=[]
    for _,m in maturities.sort_values("Days_To_Expiration").iterrows():
        key=tuple(m[col] for col in KEY)
        d,s,q,g=describe(sg.get_group(key),kg.get_group(key),m,spot)
        ds.append(d);ss.append(s);qq.extend(q);gg.extend(g)
    densities=pd.concat(ds,ignore_index=True)
    summary=pd.DataFrame(ss);quantiles=pd.DataFrame(qq);grid=pd.DataFrame(gg)
    wide=quantiles.pivot(index=KEY,columns="Quantile_Level_Pct",values="Quantile_Spot_Return_Pct")
    wide.columns=[f"Q{int(round(p)):02d}_Spot_Return_Pct" for p in wide.columns]
    selected=selection[KEY+["Target_Maturity_Days"]].merge(summary,on=KEY,validate="one_to_one")
    selected=selected.merge(wide.reset_index(),on=KEY,validate="one_to_one").sort_values("Target_Maturity_Days")
    table_fields=["Target_Maturity_Days","Expiration_Date","Left_Tail_Mass_Pct","Observed_Support_Mass_Pct",
                  "Right_Tail_Mass_Pct","Probability_Below_Spot_Pct","Tail_Moment_Compatible_Within_Tolerance"]
    print("\nSelected maturity probability coverage (%):")
    print(selected[table_fields].to_string(index=False,float_format=lambda x:f"{x:.5f}"))
    print("\nSelected spot-return quantiles (%) - not renormalised:")
    print(selected[["Target_Maturity_Days","Expiration_Date","Q01_Spot_Return_Pct","Q05_Spot_Return_Pct",
                    "Q50_Spot_Return_Pct","Q95_Spot_Return_Pct","Q99_Spot_Return_Pct"]].to_string(index=False,float_format=lambda x:f"{x:.5f}"))
    selected_quantiles=quantiles.merge(selection[KEY+["Target_Maturity_Days"]],on=KEY,validate="many_to_one")
    print("\nFitted vs ATM-lognormal spot-return quantiles (%):")
    print(selected_quantiles[selected_quantiles.Quantile_Level_Pct.isin([5.,50.,95.])][
        ["Target_Maturity_Days","Quantile_Level_Pct","Quantile_Spot_Return_Pct",
         "ATM_Lognormal_Quantile_Spot_Return_Pct","Fitted_Minus_Lognormal_Return_PP","Quantile_Status"]]
        .sort_values(["Target_Maturity_Days","Quantile_Level_Pct"]).to_string(index=False,float_format=lambda x:f"{x:.5f}"))
    print("\nQuantile coverage by probability level:")
    print(quantiles.groupby("Quantile_Level_Pct").Quantile_Status.value_counts().unstack(fill_value=0).to_string())
    require(np.isfinite(densities[["Probability_Mass","Normalized_Density","Left_CDF","Right_CDF"]]).all().all(),
            "Non-finite density or CDF")
    require(len(densities)==len(segments) and len(quantiles)==len(maturities)*len(LEVELS),"Output count mismatch")
    require(all(sha(p)==h for p,h in hashes.items()),"Input changed during computation")
    result=dict(Fitted_Maturities=len(summary),Density_Segments=len(densities),Selected_Maturities=len(selected),
       Quantile_Requests=len(quantiles),Observed_Support_Quantiles=int(quantiles.Quantile_Status.eq("Observed support").sum()),
       Tail_Or_Boundary_Quantiles=int(quantiles.Quantile_Spot_Return_Pct.isna().sum()),
       Negative_Corrected_Mass_Segments=int(densities.Probability_Mass.lt(0).sum()),
       Negative_Raw_Mass_Segments=int(summary.Negative_Raw_Mass_Segments.sum()),
       Max_Slope_Correction=summary.Max_Absolute_Slope_Correction.max(),
       Max_Probability_Mass_Error=summary.Probability_Mass_Error.max(),
       Max_Normalized_First_Moment_Error=summary.Normalized_First_Moment_Error.max(),
       Tail_Moment_Compatible_Maturities=int(summary.Tail_Moment_Compatible_Within_Tolerance.sum()),
       Max_Unobserved_Tail_Mass_Pct=summary.Unobserved_Tail_Mass_Pct.max(),
       Calendar_Consistent_Checked_Overlaps=True,
       Input_Hashes_Unchanged=True,Quote_Freshness_Verified=flag(meta.Quote_Freshness_Verified.iloc[0]),
       Tail_Extrapolation=False,Observed_Mass_Renormalized=False,Global_No_Arbitrage_Certified=False)
    print("\nFinal risk-neutral distribution validation:")
    for key,value in result.items():
        print(f"{key}: {value}")
    if result["Tail_Moment_Compatible_Maturities"]!=len(summary):
        print("REVIEW: some boundary tail first moments are incompatible within tolerance; do not infer full distributions.")
    tables={
        "option_risk_neutral_density_segments.csv":densities,
        "option_risk_neutral_distribution_summary.csv":summary,
        "option_risk_neutral_quantiles.csv":quantiles,
        "option_risk_neutral_selected_summary.csv":selected,
        "option_risk_neutral_cdf_grid.csv":grid,
        "option_risk_neutral_validation.csv":pd.DataFrame([result]),
    }
    out.mkdir(parents=True,exist_ok=True)
    require(not any((out/name).resolve() in [p.resolve() for p in paths] for name in tables),"Would overwrite input")
    for name,frame in tables.items():
        dst=out/name;tmp=dst.with_suffix(".csv.tmp")
        frame.to_csv(tmp,index=False);tmp.replace(dst)
    plot_distributions(densities,selected,report,timestamp.strftime("%Y-%m-%d %H:%M UTC"))
    require(all(sha(p)==h for p,h in hashes.items()),"Input changed during output generation")
    print("\nSaved 6 derived CSVs and 2 charts. Original fitted surface preserved.")
    print("Observed-support distribution extraction completed; full-tail risk bounds remain a separate exercise.")


if __name__ == "__main__":
    main()

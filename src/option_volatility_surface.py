"""Milestone 6C.4: shape-constrained SPXW price and volatility surface.

Fits C^1 piecewise-quadratic normalized call curves on observed strike support.
Calls converted from OTM puts by the previously calibrated parity relation.
Linear programs enforce strike monotonicity, convexity, slope bounds and calendar
ordering between adjacent expiries (also consecutive selected expiries), on
shared normalized-strike support. Uses quote-interval relaxation if needed,
then minimizes spread-weighted midpoint distances plus a declared density
total-variation penalty. No extrapolation or unobserved tail completion.
"""
from __future__ import annotations

import argparse
import hashlib
from pathlib import Path
import time

import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.optimize import linprog
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from market_implied_volatility import solve_iv

ROOT = Path(__file__).resolve().parent.parent
KEY = ["Snapshot_ID", "Expiration_Date"]
INPUTS = ["option_market_iv_smile_points.csv", "option_market_iv_maturity_summary.csv",
          "option_chain_maturity_selection.csv", "option_chain_metadata.csv"]
B = 10000.0                # price and slope scaling: forward-price basis points
MIN_SPREAD_POINTS = 0.05  # floor of half spread for weighting
DEFAULT_TV = 0.10          # density total-variation regularization, documented assumption
QUOTE_TOL_POINTS = 1e-5
SHAPE_TOL = 1e-8
CAL_TOL_BP = 1e-5
MAX_CUT_ROUNDS = 5


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def load(folder, selected_only):
    q, summary, selection, meta = [pd.read_csv(folder / name) for name in INPUTS]
    needed = KEY + ["Contract_Symbol", "Option_Type", "Strike_Price", "Strike_To_Forward",
                    "Bid", "Ask", "Mid_Price", "Mid_IV_Pct", "Smile_Candidate",
                    "Preferred_OTM_Quote", "Spot_Price", "Discount_Factor", "Forward_Price",
                    "Days_To_Expiration", "Time_To_Expiration_Years", "Tight_Smile_Candidate"]
    missing = set(needed)-set(q.columns)
    if missing:
        raise ValueError(f"Smile points missing columns: {sorted(missing)}")
    for df in [q, summary, selection]:
        df["Expiration_Date"] = pd.to_datetime(df["Expiration_Date"], errors="raise").dt.normalize()
    if q.empty or len(meta)!=1 or selection.empty:
        raise ValueError("Invalid smile or metadata input")
    for col in ["Smile_Candidate","Preferred_OTM_Quote"]:
        if not q[col].astype(str).str.lower().isin(["true","1"]).all():
            raise ValueError(f"Non-eligible {col} in smile points")
    if q["Snapshot_ID"].nunique()!=1 or not summary["Snapshot_ID"].eq(q["Snapshot_ID"].iloc[0]).all():
        raise ValueError("Snapshot IDs do not reconcile")
    if q.duplicated(KEY+["Strike_Price"]).any() or q["Contract_Symbol"].duplicated().any():
        raise ValueError("Unexpected duplicate OTM smile strike")
    for col in ["Strike_Price","Strike_To_Forward","Bid","Ask","Mid_Price","Mid_IV_Pct",
                "Spot_Price","Discount_Factor","Forward_Price","Days_To_Expiration","Time_To_Expiration_Years"]:
        q[col]=pd.to_numeric(q[col],errors="raise")
        if not np.isfinite(q[col]).all():
            raise ValueError(f"Nonfinite {col}")
    if not ((q["Bid"]>0)&(q["Ask"]>=q["Bid"])&(q["Strike_Price"]>0)&
            (q["Forward_Price"]>0)&(q["Discount_Factor"]>0)&(q["Time_To_Expiration_Years"]>0)).all():
        raise ValueError("Invalid OTM quote or forward calibration")
    if not np.allclose(q["Strike_To_Forward"],q["Strike_Price"]/q["Forward_Price"],atol=1e-9,rtol=0):
        raise ValueError("Normalized strike mismatch")
    if not np.allclose(q["Mid_Price"],(q["Bid"]+q["Ask"])/2,atol=1e-6,rtol=0):
        raise ValueError("Midpoint mismatch")
    if selection["Expiration_Date"].duplicated().any() or summary["Expiration_Date"].duplicated().any():
        raise ValueError("Duplicate expiration in summary/selection")
    size=q.groupby("Expiration_Date").size()
    for row in summary.itertuples(index=False):
        if size.get(row.Expiration_Date,0)!=row.Smile_Candidates:
            raise ValueError("Smile point counts differ from maturity summary")
    sel=set(selection["Expiration_Date"])
    if not sel.issubset(set(q["Expiration_Date"])):
        raise ValueError("Missing selected maturity smile points")
    if selected_only:
        q=q.loc[q["Expiration_Date"].isin(sel)].copy()
    q=q.sort_values(["Expiration_Date","Strike_Price"]).reset_index(drop=True)
    is_put=q["Option_Type"].astype(str).str.lower().eq("put")
    is_call=q["Option_Type"].astype(str).str.lower().eq("call")
    if not (is_put|is_call).all():
        raise ValueError("Unknown option type")
    x=q["Strike_To_Forward"].to_numpy(float)
    if ((is_put&(x>=1))|(is_call&(x<1))).any():
        raise ValueError("Non-OTM preferred option in smile input")
    df=q["Discount_Factor"]*q["Forward_Price"]
    parity=np.where(is_put,1-x,0)
    for label in ["Bid","Ask","Mid_Price"]:
        name={"Bid":"Call_Bid_BP","Ask":"Call_Ask_BP","Mid_Price":"Call_Mid_BP"}[label]
        q[name]=B*(q[label]/df+parity)
    spot=float(meta["Spot_Price"].iloc[0])
    if not np.allclose(q["Spot_Price"],spot,atol=1e-6,rtol=0):
        raise ValueError("Metadata spot mismatch")
    ts=pd.to_datetime(meta["Snapshot_Timestamp_UTC"].iloc[0],utc=True)
    return q,summary,selection,meta,ts


class Rows:
    def __init__(self,nvars):
        self.nvars=nvars
        self.rr=[]; self.cc=[]; self.vv=[]; self.rhs=[]
    def add(self, terms, rhs=0.0):
        r=len(self.rhs)
        for i,v in terms:
            if v != 0.0:
                self.rr.append(r); self.cc.append(int(i)); self.vv.append(float(v))
        self.rhs.append(float(rhs))
    def matrix(self):
        return sp.coo_matrix((self.vv,(self.rr,self.cc)),
                             shape=(len(self.rhs),self.nvars)).tocsr(),np.asarray(self.rhs)


def groups(q,selection):
    gg=[]
    selected_dates=set(selection["Expiration_Date"])
    for expiry,g in q.groupby("Expiration_Date",sort=True):
        x=g["Strike_To_Forward"].to_numpy(float)
        if len(x)<3 or not (np.diff(x)>1e-10).all():
            raise ValueError(f"Insufficient/duplicate normalized strikes: {expiry}")
        for field in ("Forward_Price","Discount_Factor","Time_To_Expiration_Years"):
            if g[field].nunique()!=1:
                raise ValueError(f"Inconsistent {field} within expiry")
        gg.append({"expiry":expiry,"idx":g.index.to_numpy(int),"x":x,
                   "selected":expiry in selected_dates})
    return gg


def eval_terms(g,x,n):
    """Coefficients evaluating c(x)*B within one interval."""
    xx=g["x"]; idx=g["idx"]
    if not (xx[0]-1e-12<=x<=xx[-1]+1e-12):
        raise ValueError("Curve evaluation outside observed support")
    i=int(np.clip(np.searchsorted(xx,x,side="right")-1,0,len(xx)-2))
    h=float(np.clip(x-xx[i],0,xx[i+1]-xx[i])); dx=xx[i+1]-xx[i]
    quadratic=h*h/(2*dx)
    return [(idx[i],1.0),(n+idx[i],h-quadratic),(n+idx[i+1],quadratic)]


def curve_eval(g, points, beta,n):
    x=np.asarray(points,float); xx=g["x"]; idx=g["idx"]
    if (x<xx[0]-1e-10).any() or (x>xx[-1]+1e-10).any():
        raise ValueError("Evaluation outside support")
    i=np.clip(np.searchsorted(xx,x,side="right")-1,0,len(xx)-2)
    h=np.clip(x-xx[i],0,xx[i+1]-xx[i]); dx=xx[i+1]-xx[i]
    left=beta[n+idx[i]]; right=beta[n+idx[i+1]]
    return beta[idx[i]] + left*h + .5*(right-left)*h*h/dx


def calendar_pairs(gg):
    pairs={(i,i+1) for i in range(len(gg)-1)}
    sel=[i for i,g in enumerate(gg) if g["selected"]]
    pairs.update(zip(sel[:-1],sel[1:]))
    out=[]
    for i,j in sorted(pairs):
        x1,x2=gg[i]["x"],gg[j]["x"]
        lo=max(x1[0],x2[0]); hi=min(x1[-1],x2[-1])
        if hi<=lo:
            continue
        nodes=np.unique(np.r_[lo,hi,x1[(x1>lo)&(x1<hi)],x2[(x2>lo)&(x2<hi)]])
        out.append({"i":i,"j":j,"nodes":nodes,
                    "kind":"Adjacent maturity" if j==i+1 else "Selected maturity"})
    return out


def add_calendar(rows,gg,pair,points,n):
    for x in points:
        terms=eval_terms(gg[pair["i"]],float(x),n)+[
            (i,-v) for i,v in eval_terms(gg[pair["j"]],float(x),n)]
        rows.add(terms)


def build_problem(q,gg,pairs):
    n=len(q)
    # Hidden variables: c, slope, quote-interval slack, absolute midpoint gap,
    # then absolute change in density between adjoining strike segments.
    r_count=sum(len(g["idx"])-2 for g in gg)
    nvars=4*n+r_count
    ub=Rows(nvars); eq=Rows(nvars)
    x=q["Strike_To_Forward"].to_numpy(float)
    bid=q["Call_Bid_BP"].to_numpy(float); ask=q["Call_Ask_BP"].to_numpy(float); mid=q["Call_Mid_BP"].to_numpy(float)
    weight=1/np.maximum((ask-bid)/2,B*MIN_SPREAD_POINTS/(q["Discount_Factor"]*q["Forward_Price"]).to_numpy(float))
    for i in range(n):
        ub.add([(i,-1),(2*n+i,-1)],-bid[i])
        ub.add([(i,1),(2*n+i,-1)],ask[i])
        ub.add([(i,1),(3*n+i,-1)],mid[i])
        ub.add([(i,-1),(3*n+i,-1)],-mid[i])
    r=4*n
    for g in gg:
        idx=g["idx"]; dx=np.diff(g["x"])
        # A nonnegative mean-one terminal variable has c(0)=1.
        # The tangent at the lowest observed strike cannot exceed c(0).
        # This is a necessary boundary moment condition, not a tail fit.
        ub.add([(idx[0],1.0),(n+idx[0],-g["x"][0])],B)
        for a,b,step in zip(idx[:-1],idx[1:],dx):
            # C^1 quadratic integral of a linearly interpolated digital slope.
            eq.add([(b,1),(a,-1),(n+a,-step/2),(n+b,-step/2)])
            ub.add([(n+a,1),(n+b,-1)])
        for m in range(1,len(idx)-1):
            h1=dx[m-1]; h2=dx[m]
            terms=[(n+idx[m-1],1/(B*h1)),(n+idx[m],-1/(B*h1)-1/(B*h2)),
                   (n+idx[m+1],1/(B*h2))]
            ub.add(terms+[(r,-1)])
            ub.add([(i,-v) for i,v in terms]+[(r,-1)])
            r+=1
    if r!=nvars:
        raise ValueError("Regularization indexing failure")
    for pair in pairs:
        knots=pair["nodes"]
        add_calendar(ub,gg,pair,np.r_[knots,(knots[:-1]+knots[1:])/2],n)
    bounds=[(B*max(1-v,0),B) for v in x]+[(-B,0)]*n+[(0,None)]*(2*n+r_count)
    c1=np.zeros(nvars);c1[2*n:3*n]=weight
    return ub,eq,bounds,c1,weight


def calendar_validate(gg,pairs,beta,n):
    """Analytically check each piecewise quadratic difference over overlap.
    Maxima occur at endpoints or, if concave, at an interior stationary point.
    """
    diagnostics=[];cuts=[]
    for pair in pairs:
        g,h=gg[pair["i"]],gg[pair["j"]]; x=pair["nodes"]
        lo,hi=x[:-1],x[1:]; mid=(lo+hi)/2
        y=curve_eval(g,x,beta,n)-curve_eval(h,x,beta,n)
        ym=curve_eval(g,mid,beta,n)-curve_eval(h,mid,beta,n)
        a=2*(y[:-1]+y[1:]-2*ym); b=y[1:]-y[:-1]-a
        with np.errstate(divide="ignore",invalid="ignore"):
            t=-b/(2*a)
        ok=(a<0)&(t>0)&(t<1)
        xv=lo[ok]+(hi[ok]-lo[ok])*t[ok]
        yv=curve_eval(g,xv,beta,n)-curve_eval(h,xv,beta,n) if len(xv) else np.array([])
        allx=np.r_[x,xv]; ally=np.r_[y,yv]
        m=int(np.argmax(ally)); maxdiff=float(ally[m])
        if len(xv) and (yv>CAL_TOL_BP).any():
            cuts.append((pair,xv[yv>CAL_TOL_BP]))
        if (y>CAL_TOL_BP).any():
            cuts.append((pair,x[y>CAL_TOL_BP]))
        diagnostics.append({"Earlier_Expiration_Date":g["expiry"],"Later_Expiration_Date":h["expiry"],
                            "Pair_Type":pair["kind"],"Overlap_Lower_Strike_To_Forward":x[0],
                            "Overlap_Upper_Strike_To_Forward":x[-1],"Quadratic_Intervals_Checked":len(x)-1,
                            "Interior_Maxima_Checked":int(ok.sum()),
                            "Max_Earlier_Minus_Later_Call_BP":maxdiff,
                            "Max_Difference_Strike_To_Forward":allx[m],
                            "Calendar_Consistent_On_Overlap":maxdiff<=CAL_TOL_BP})
    return pd.DataFrame(diagnostics),cuts


def fit_lp(q,gg,pairs,tv,time_limit):
    n=len(q); ub,eq,bounds,c1,weight=build_problem(q,gg,pairs)
    Aeq,beq=eq.matrix()
    c2=np.zeros_like(c1);c2[3*n:4*n]=weight;c2[4*n:]=tv
    options={"primal_feasibility_tolerance":1e-8,"dual_feasibility_tolerance":1e-8,
             "time_limit":time_limit}
    logs=[]
    for iteration in range(1,MAX_CUT_ROUNDS+1):
        A,b=ub.matrix()
        print(f"LP round {iteration}: {len(q)} quote nodes, {len(c1)} variables, {A.shape[0]:,} inequalities; minimizing interval relaxation...",flush=True)
        start=time.perf_counter()
        stage1=linprog(c1,A_ub=A,b_ub=b,A_eq=Aeq,b_eq=beq,bounds=bounds,method="highs",options=options)
        elapsed=time.perf_counter()-start
        print(f"  Stage 1 status {stage1.status}, elapsed {elapsed:.2f}s",flush=True)
        if not stage1.success:
            raise RuntimeError("Interval-fit LP failed: "+stage1.message+
                               " ; try --selected-only as a diagnostic, or increase --time-limit")
        optimum=float(stage1.fun)
        tolerance=max(1e-6,abs(optimum)*1e-7)
        cap=sp.csr_matrix(c1.reshape(1,-1))
        A2=sp.vstack([A,cap],format="csr"); b2=np.r_[b,optimum+tolerance]
        print("  Stage 2: midpoint fit plus density regularization...",flush=True)
        start=time.perf_counter()
        # Warm starts are not supported by scipy HiGHS; solve the second LP independently.
        stage2=linprog(c2,A_ub=A2,b_ub=b2,A_eq=Aeq,b_eq=beq,bounds=bounds,method="highs",options=options)
        elapsed2=time.perf_counter()-start
        print(f"  Stage 2 status {stage2.status}, elapsed {elapsed2:.2f}s",flush=True)
        if not stage2.success:
            raise RuntimeError("Midpoint/smoothing LP failed: "+stage2.message+
                               " ; try --selected-only as a diagnostic, or increase --time-limit")
        beta=stage2.x
        cal,cuts=calendar_validate(gg,pairs,beta,n)
        violations=int((~cal["Calendar_Consistent_On_Overlap"]).sum()) if not cal.empty else 0
        cost=float(c1@beta)
        cut_count=sum(len(x) for _,x in cuts)
        logs.append({"Round":iteration,"Stage1_Status":stage1.status,"Stage2_Status":stage2.status,
                     "Minimum_Weighted_Quote_Slack":optimum,"Retained_Weighted_Quote_Slack":cost,
                     "Stage2_Objective":float(stage2.fun),"Stage1_Runtime_Seconds":elapsed,
                     "Stage2_Runtime_Seconds":elapsed2,"Calendar_Pair_Failures":violations,
                     "Calendar_Cuts_Required":cut_count,"TV_Penalty":tv})
        print(f"  Minimum weighted interval slack {optimum:.7g}; calendar pairs requiring refinement {violations}",flush=True)
        if violations==0:
            break
        if iteration<MAX_CUT_ROUNDS:
            for pair,points in cuts:
                add_calendar(ub,gg,pair,points,n)
    return beta,cal,pd.DataFrame(logs)


def iv_at_call(c,x,F,D,T):
    call=x>=1.0
    otm=c if call else c-(1-x)
    price=otm*D*F
    sigma,status,error=solve_iv(price,F,x*F,T,D,call)
    return price,100*sigma,status,error


def outputs(q,gg,beta,selection):
    n=len(q)
    fitted=q.copy()
    fitted["Fitted_Normalized_Call"]=beta[:n]/B
    fitted["Fitted_Normalized_Call_Slope"]=beta[n:2*n]/B
    # Midpoint and bid/ask gap remain in original SPX index points.
    df=fitted["Discount_Factor"]*fitted["Forward_Price"]
    is_put=fitted["Option_Type"].astype(str).str.lower().eq("put")
    fitted["Fitted_OTM_Price"]=df*(fitted["Fitted_Normalized_Call"]-
                                    np.where(is_put,1-fitted["Strike_To_Forward"],0))
    fitted["Fit_Minus_Mid_Price"]=fitted["Fitted_OTM_Price"]-fitted["Mid_Price"]
    fitted["Quote_Interval_Gap_Points"]=np.maximum(0,np.maximum(fitted["Bid"]-fitted["Fitted_OTM_Price"],fitted["Fitted_OTM_Price"]-fitted["Ask"]))
    fitted["Outside_Quote_Interval"]=fitted["Quote_Interval_Gap_Points"]>QUOTE_TOL_POINTS
    out_iv=[]
    for row in fitted.itertuples(index=False):
        _,iv,status,error=iv_at_call(row.Fitted_Normalized_Call,row.Strike_To_Forward,row.Forward_Price,
                                    row.Discount_Factor,row.Time_To_Expiration_Years)
        out_iv.append((iv,status,error))
    fitted[["Fitted_IV_Pct","Fitted_IV_Status","Fitted_IV_Repricing_Error"]]=pd.DataFrame(out_iv,index=fitted.index)
    fitted["Fitted_Minus_Mid_IV_PP"]=fitted["Fitted_IV_Pct"]-fitted["Mid_IV_Pct"]
    seg=[]; grid=[]; summary=[]
    for g in gg:
        idx=g["idx"]; x=g["x"]; z=fitted.loc[idx]
        F=float(z["Forward_Price"].iloc[0]); D=float(z["Discount_Factor"].iloc[0])
        T=float(z["Time_To_Expiration_Years"].iloc[0]); sid=z["Snapshot_ID"].iloc[0]
        days=int(z["Days_To_Expiration"].iloc[0])
        c=beta[idx]/B; slope=beta[n+idx]/B; dx=np.diff(x); ds=np.diff(slope)
        density=ds/dx
        continuity=(np.diff(c)-dx*(slope[:-1]+slope[1:])/2)
        mass=float(ds.sum())
        min_density=float(density.min())
        if (slope.min()<-1-SHAPE_TOL or slope.max()>SHAPE_TOL or ds.min()<-SHAPE_TOL or
                np.max(np.abs(continuity))>SHAPE_TOL or np.min(c-np.maximum(1-x,0))<-SHAPE_TOL or c.max()>1+SHAPE_TOL or
                c[0]-x[0]*slope[0]>1+SHAPE_TOL):
            raise ValueError(f"Shape validation failed for {g['expiry'].date()}")
        for i in range(len(dx)):
            seg.append((sid,g["expiry"],days,T,F,D,x[i],x[i+1],x[i]*F,x[i+1]*F,
                        c[i],c[i+1],slope[i],slope[i+1],density[i],ds[i],continuity[i]))
        atm=np.nan
        if x[0]<=1<=x[-1]:
            atm_c=curve_eval(g,[1],beta,n)[0]/B
            _,atm,_,_=iv_at_call(atm_c,1,F,D,T)
        for m in np.linspace(.80,1.20,161):
            if x[0]<=m<=x[-1]:
                c_m=curve_eval(g,[m],beta,n)[0]/B
                price,iv,status,_=iv_at_call(c_m,m,F,D,T)
                grid.append((sid,g["expiry"],days,T,F,D,m,m*F,c_m,price,iv,status))
            else:
                grid.append((sid,g["expiry"],days,T,F,D,m,m*F,np.nan,np.nan,np.nan,"Outside observed support"))
        summary.append({
            "Snapshot_ID":sid,"Expiration_Date":g["expiry"],"Days_To_Expiration":days,
            "Time_To_Expiration_Years":T,"Forward_Price":F,"Discount_Factor":D,
            "Fitted_Quote_Nodes":len(z),"Inside_Quote_Interval_Pct":100*(~z["Outside_Quote_Interval"]).mean(),
            "Outside_Quote_Intervals":int(z["Outside_Quote_Interval"].sum()),
            "Mean_Absolute_Mid_Price_Adjustment":z["Fit_Minus_Mid_Price"].abs().mean(),
            "Max_Absolute_Mid_Price_Adjustment":z["Fit_Minus_Mid_Price"].abs().max(),
            "Max_Quote_Interval_Gap_Points":z["Quote_Interval_Gap_Points"].max(),
            "Fitted_IV_Solved":int(z["Fitted_IV_Status"].eq("Solved").sum()),
            "Mean_Absolute_Fitted_IV_Adjustment_PP":z["Fitted_Minus_Mid_IV_PP"].abs().mean(),
            "Fitted_ATM_IV_Pct":atm,"Observed_Min_Strike_To_Forward":x[0],"Observed_Max_Strike_To_Forward":x[-1],
            "Minimum_Segment_Density_Normalized":min_density,"Observed_Support_Probability_Mass":mass,
            "Max_Continuity_Error_Normalized":np.abs(continuity).max(),
            "Minimum_Normalized_Call_Slope":slope.min(),"Maximum_Normalized_Call_Slope":slope.max(),
            "Left_Boundary_Tangent_At_Zero":c[0]-x[0]*slope[0],
        })
    segments=pd.DataFrame(seg,columns=KEY+["Days_To_Expiration","Time_To_Expiration_Years","Forward_Price","Discount_Factor",
                        "Left_Strike_To_Forward","Right_Strike_To_Forward","Left_Strike","Right_Strike",
                        "Left_Normalized_Call","Right_Normalized_Call","Left_Normalized_Call_Slope",
                        "Right_Normalized_Call_Slope","Normalized_Density_Constant","Segment_Probability_Mass",
                        "Continuity_Error_Normalized"])
    grid=pd.DataFrame(grid,columns=KEY+["Days_To_Expiration","Time_To_Expiration_Years","Forward_Price","Discount_Factor",
                      "Strike_To_Forward","Strike_Price","Fitted_Normalized_Call","Fitted_OTM_Price","Fitted_IV_Pct","Fitted_IV_Status"])
    summary=pd.DataFrame(summary)
    selected=selection[["Expiration_Date","Target_Maturity_Days"]].merge(summary,on="Expiration_Date",how="inner",validate="one_to_one")
    return fitted,segments,grid,summary,selected


def plot_surface(fitted,grid,selected,report,ts):
    report.mkdir(parents=True,exist_ok=True)
    plt.style.use("seaborn-v0_8-whitegrid")
    # Display discrete maturity rows (not unverified extrapolation in strike/time).
    matrix=grid.pivot(index="Time_To_Expiration_Years",columns="Strike_To_Forward",values="Fitted_IV_Pct").sort_index()
    fig,ax=plt.subplots(figsize=(11,6),layout="constrained")
    x=100*matrix.columns.to_numpy(float); y=365*matrix.index.to_numpy(float)
    mesh=ax.pcolormesh(x,y,np.ma.masked_invalid(matrix.to_numpy(float)),shading="nearest",cmap="viridis")
    ax.axvline(100,color="white",ls="--",lw=1)
    ax.set_xlabel("Strike / forward (%)");ax.set_ylabel("Elapsed calendar days to expiry")
    ax.set_title(f"SPXW constrained volatility surface | {ts:%d %b %Y %H:%M} UTC\n"
                 "Observed maturity rows; unobserved strike support masked")
    fig.colorbar(mesh,ax=ax,label="Fitted annualised IV (%)")
    fig.savefig(report/"spx_constrained_volatility_surface.png",dpi=180,bbox_inches="tight")
    plt.close(fig)
    fig,axes=plt.subplots(2,3,figsize=(14,8),layout="constrained")
    for ax,(_,r) in zip(axes.flat,selected.iterrows()):
        expiry=r["Expiration_Date"]
        z=fitted.loc[fitted["Expiration_Date"].eq(expiry)&fitted["Strike_To_Forward"].between(.8,1.2)]
        g=grid.loc[grid["Expiration_Date"].eq(expiry)]
        ax.scatter(100*z["Strike_To_Forward"],z["Mid_IV_Pct"],s=8,alpha=.38,color="#66788a",label="Observed midpoint")
        ax.plot(100*g["Strike_To_Forward"],g["Fitted_IV_Pct"],color="#087e8b",lw=1.5,label="Shape-constrained fit")
        ax.axvline(100,color="#777777",ls="--",lw=.7)
        ax.set_title(f"{expiry:%d %b %Y} · {int(r['Days_To_Expiration'])}d")
        ax.set_xlabel("Strike / forward (%)");ax.set_ylabel("Annualised IV (%)")
        ax.legend(frameon=False,fontsize=8)
    for ax in list(axes.flat)[len(selected):]:
        ax.axis("off")
    fig.suptitle("Selected SPXW smiles | quote midpoints and constrained price fits",fontsize=14)
    fig.savefig(report/"spx_constrained_smiles.png",dpi=180,bbox_inches="tight")
    plt.close(fig)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir",type=Path,default=ROOT/"data"/"processed")
    parser.add_argument("--output-dir",type=Path,default=ROOT/"data"/"processed")
    parser.add_argument("--report-dir",type=Path,default=ROOT/"reports"/"options")
    parser.add_argument("--selected-only",action="store_true",help="Diagnostic fit of selected maturities only; use separate output directory.")
    parser.add_argument("--tv-penalty",type=float,default=DEFAULT_TV)
    parser.add_argument("--time-limit",type=float,default=300,help="Seconds per linear program")
    args=parser.parse_args()
    if not np.isfinite(args.tv_penalty) or args.tv_penalty<0 or not np.isfinite(args.time_limit) or args.time_limit<=0:
        raise ValueError("Invalid TV penalty or time limit")
    inp=args.input_dir.resolve(); out=args.output_dir.resolve(); report=args.report_dir.resolve()
    if args.selected_only and (out==inp or report==(ROOT/"reports"/"options").resolve()):
        raise ValueError("Use separate --output-dir and --report-dir for --selected-only diagnostics")
    before={name:sha(inp/name) for name in INPUTS}
    q,summary0,selection,meta,ts=load(inp,args.selected_only)
    gg=groups(q,selection);pairs=calendar_pairs(gg)
    if len(gg)<2 or not pairs:
        raise ValueError("Need multiple overlapping maturities")
    common_lo=max(g["x"][0] for g in gg); common_hi=min(g["x"][-1] for g in gg)
    print("\nMILESTONE 6C.4 - CONSTRAINED SPXW VOLATILITY SURFACE")
    print(f"Snapshot: {ts} | fitted OTM nodes: {len(q)} | expirations: {len(gg)}")
    print(f"Calendar pairs: {len(pairs)} | common observed strike / forward support: [{common_lo:.6f}, {common_hi:.6f}]")
    print(f"Fit: normalized calls, C1 quadratic segments, density TV penalty {args.tv_penalty}.")
    print("No strike extrapolation or full-tail probability assumption.")
    print("Calendar assumptions: deterministic proportional carry and common normalized martingale; checks over shared support.")
    beta,cal,logs=fit_lp(q,gg,pairs,args.tv_penalty,args.time_limit)
    fitted,segments,grid,summary,selected=outputs(q,gg,beta,selection)
    if len(fitted)!=len(q) or len(summary)!=len(gg) or len(segments)!=len(q)-len(gg):
        raise ValueError("Surface output count mismatch")
    if {name:sha(inp/name) for name in INPUTS}!=before:
        raise ValueError("Upstream inputs changed")
    print("\nSelected maturities - fitted surface:")
    columns=["Target_Maturity_Days","Expiration_Date","Fitted_Quote_Nodes","Inside_Quote_Interval_Pct",
             "Mean_Absolute_Mid_Price_Adjustment","Max_Quote_Interval_Gap_Points","Fitted_ATM_IV_Pct",
             "Mean_Absolute_Fitted_IV_Adjustment_PP","Observed_Min_Strike_To_Forward",
             "Observed_Max_Strike_To_Forward","Observed_Support_Probability_Mass"]
    print(selected[columns].to_string(index=False,float_format=lambda x:f"{x:.6f}"))
    print("\nAll maturities - fitted quote diagnostics:")
    print(summary[["Expiration_Date","Fitted_Quote_Nodes","Inside_Quote_Interval_Pct",
                   "Outside_Quote_Intervals","Max_Quote_Interval_Gap_Points","Fitted_ATM_IV_Pct",
                   "Observed_Support_Probability_Mass"]].to_string(index=False,float_format=lambda x:f"{x:.6f}"))
    print("\nCalendar consistency summary:")
    print(cal.groupby("Pair_Type")["Calendar_Consistent_On_Overlap"].agg(["count","sum"]).to_string())
    if (~cal["Calendar_Consistent_On_Overlap"]).any():
        print("Remaining calendar diagnostics requiring review:")
        print(cal.loc[~cal["Calendar_Consistent_On_Overlap"]].to_string(index=False))
    calendar_pass=bool(cal["Calendar_Consistent_On_Overlap"].all())
    fresh=str(meta["Quote_Freshness_Verified"].iloc[0]).strip().lower() in ["true","1"]
    validation={
        "Fitted_Maturities":len(gg),"Fitted_Quote_Nodes":len(fitted),"Fitted_Quadratic_Segments":len(segments),
        "Fitted_Nodes_Inside_Quote_Interval":int((~fitted["Outside_Quote_Interval"]).sum()),
        "Fitted_Nodes_Outside_Quote_Interval":int(fitted["Outside_Quote_Interval"].sum()),
        "Inside_Quote_Interval_Pct":100*(~fitted["Outside_Quote_Interval"]).mean(),
        "Max_Quote_Interval_Gap_Points":fitted["Quote_Interval_Gap_Points"].max(),
        "Midpoint_Mean_Absolute_Adjustment_Points":fitted["Fit_Minus_Mid_Price"].abs().mean(),
        "Fitted_IV_Solved":int(fitted["Fitted_IV_Status"].eq("Solved").sum()),
        "Minimum_Segment_Density_Normalized":segments["Normalized_Density_Constant"].min(),
        "Maximum_Continuity_Error_Normalized":segments["Continuity_Error_Normalized"].abs().max(),
        "Maximum_Left_Boundary_Tangent_At_Zero":summary["Left_Boundary_Tangent_At_Zero"].max(),
        "Calendar_Pairs_Checked":len(cal),"Calendar_Pairs_Passed":int(cal["Calendar_Consistent_On_Overlap"].sum()),
        "Maximum_Earlier_Minus_Later_Call_BP":cal["Max_Earlier_Minus_Later_Call_BP"].max(),
        "Common_Observed_Support_Lower":common_lo,"Common_Observed_Support_Upper":common_hi,
        "Calendar_Consistent_Checked_Overlaps":calendar_pass,
        "Selected_Maturities_Fitted":len(selected),"Input_Hashes_Unchanged":True,
        "Quote_Freshness_Verified":fresh,"Global_No_Arbitrage_Certified":False,
        "Unobserved_Tail_Extrapolation":False,"TV_Penalty":args.tv_penalty,
        "Minimum_Weighted_Quote_Slack":logs.iloc[-1]["Minimum_Weighted_Quote_Slack"],
        "Selected_Only_Diagnostic":args.selected_only,
    }
    print("\nFinal constrained-surface validation:")
    for k,v in validation.items():
        print(f"{k}: {v}")
    tables={
        "option_surface_fitted_knots.csv":fitted,
        "option_surface_quadratic_segments.csv":segments,
        "option_surface_iv_grid.csv":grid,
        "option_surface_maturity_summary.csv":summary,
        "option_surface_selected_summary.csv":selected,
        "option_surface_calendar_validation.csv":cal,
        "option_surface_solver_runs.csv":logs,
        "option_surface_validation.csv":pd.DataFrame([validation]),
    }
    out.mkdir(parents=True,exist_ok=True)
    for name,frame in tables.items():
        dst=out/name; tmp=dst.with_suffix(".csv.tmp")
        frame.to_csv(tmp,index=False);tmp.replace(dst)
    plot_surface(fitted,grid,selected,report,ts)
    print("\nSaved 8 derived CSVs and 2 charts. Original smile data preserved.")
    if not calendar_pass:
        print("REVIEW: calendar checks still require refinement. Do not certify surface consistency.")
    print("Only observed support fitted; density integration and tail-risk bounds belong in the next milestone.")


if __name__=="__main__":
    main()

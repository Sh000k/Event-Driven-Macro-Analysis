"""Milestone 6C.7: integrate the SPXW snapshot research.

Read existing 6C.2–6C.6 outputs, reconcile their snapshot and validation
records, and generate a standalone HTML case study plus Markdown appendix.
Optional --dashboard creates an enhanced copy of the historical dashboard;
the original builder, frozen data, and original dashboard are not overwritten.
No model refit or new data download.
"""
from __future__ import annotations

import argparse
import base64
import hashlib
import html
import io
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[1]
KEY=["Snapshot_ID","Expiration_Date"]
FILES={
    "meta":"option_chain_metadata.csv",
    "chain":"option_chain_validation.csv",
    "economic":"option_economic_consistency_validation.csv",
    "iv":"option_market_iv_validation.csv",
    "surface":"option_surface_validation.csv",
    "dist":"option_risk_neutral_validation.csv",
    "tail":"option_tail_risk_validation.csv",
    "ivsel":"option_market_iv_selected_summary.csv",
    "surfs":"option_surface_maturity_summary.csv",
    "dists":"option_risk_neutral_distribution_summary.csv",
    "dsel":"option_risk_neutral_selected_summary.csv",
    "audit":"option_tail_moment_audit.csv",
    "risk":"option_tail_risk_by_maturity.csv",
    "probs":"option_tail_probability_bounds.csv",
}
SINGLE=("meta","chain","economic","iv","surface","dist","tail")


def fail(message):
    raise ValueError(message)


def check(condition,message):
    if not bool(condition):
        fail(message)


def flag(value):
    return str(value).strip().lower() in ("true","1","1.0")


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def close(a,b,message,atol=1e-7):
    check(np.allclose(a,b,atol=atol,rtol=0,equal_nan=False),message)


def load(folder):
    paths={k:folder/name for k,name in FILES.items()}
    hashes={k:sha(p) for k,p in paths.items()}
    frames={k:pd.read_csv(p,dtype={"Snapshot_ID":str}) for k,p in paths.items()}
    for k in SINGLE:
        check(len(frames[k])==1,f"{FILES[k]} must have one row")
    v={k:frames[k].iloc[0] for k in SINGLE}
    for k in ("economic","iv","surface","dist","tail"):
        check(flag(v[k].Input_Hashes_Unchanged),f"{k}: input integrity check failed")
        check(not flag(v[k].Global_No_Arbitrage_Certified),f"{k}: unexpected global certification flag")
        check(flag(v[k].Quote_Freshness_Verified)==flag(v["meta"].Quote_Freshness_Verified),
              f"{k}: quote freshness flag inconsistent")
    check(flag(v["chain"].Record_Count_Reconciled) and flag(v["economic"].Candidate_And_Pair_Reconciliation),
          "Quote/pair reconciliation failed")
    check(int(v["chain"].Potential_Option_Records)==int(v["chain"].Candidate_Quotes)+int(v["chain"].Rejected_Quotes),
          "Raw quote population not reconciled")
    check(int(v["chain"].Candidate_Quotes)==int(v["economic"].Candidate_Quotes)==int(v["iv"].Candidate_Quotes),
          "Inconsistent candidate quote counts")
    check(int(v["chain"].Matched_Call_Put_Pairs)==int(v["economic"].Matched_Pairs),"Pair counts disagree")
    check(int(v["economic"].Estimated_Maturities)==int(v["economic"].Feasible_Calibration_Intervals),
          "Not all calibrated maturities have feasible parity intervals")
    check(int(v["iv"].Smile_Candidates)==int(v["surface"].Fitted_Quote_Nodes)
          ==int(v["surface"].Fitted_Nodes_Inside_Quote_Interval),
          "Surface does not reconcile to smile candidates inside quote intervals")
    check(flag(v["surface"].Calendar_Consistent_Checked_Overlaps) and
          int(v["surface"].Calendar_Pairs_Checked)==int(v["surface"].Calendar_Pairs_Passed),
          "Calendar consistency not passed")
    check(not flag(v["surface"].Selected_Only_Diagnostic),"Full 6C.4 surface required")
    check(not flag(v["surface"].Unobserved_Tail_Extrapolation),"Unexpected surface extrapolation")
    for k in ("dist","tail"):
        check(not flag(v[k].Tail_Extrapolation) and not flag(v[k].Observed_Mass_Renormalized),
              "Unexpected tail extrapolation or renormalisation")
    check(flag(v["tail"].Risk_Neutral_Not_Physical),"Missing risk-neutral scope flag")
    check(int(v["dist"].Negative_Corrected_Mass_Segments)==0,"Negative corrected probability")
    check(int(v["surface"].Fitted_Quadratic_Segments)==int(v["dist"].Density_Segments),"Segment counts disagree")
    meta=v["meta"]
    snapshot=str(meta.SHA256)
    check(bool(re.fullmatch(r"[a-fA-F0-9]{64}",snapshot)),"Expected source SHA256 from metadata")
    sid=snapshot[:16]
    for k in ("ivsel","surfs","dists","dsel","audit","risk","probs"):
        f=frames[k]
        check(not f.empty and f.Snapshot_ID.eq(sid).all(),f"{k}: snapshot mismatch with metadata SHA256 prefix")
        f["Expiration_Date"]=pd.to_datetime(f.Expiration_Date,errors="raise").dt.strftime("%Y-%m-%d")
        if "Spot_Price" in f:
            close(f.Spot_Price,float(meta.Spot_Price),f"{k}: inconsistent spot")
        additional=["Confidence_Pct"] if k=="risk" else (["Spot_Return_Threshold_Pct"] if k=="probs" else [])
        check(not f.duplicated(KEY+additional).any(),f"{k}: duplicated key")
    n=int(v["surface"].Fitted_Maturities)
    check(n>0 and n==int(v["dist"].Fitted_Maturities)==int(v["tail"].Maturities)
          ==int(v["iv"].Expiration_Dates)==int(v["economic"].Maturities),"Maturity count mismatch")
    keys=set(frames["surfs"][KEY].itertuples(index=False,name=None))
    check(len(keys)==n,"Surface maturity keys missing")
    for k in ("dists","audit","risk","probs"):
        check(set(frames[k][KEY].itertuples(index=False,name=None))==keys,f"{k}: differing maturity coverage")
    check(int(frames["surfs"].Fitted_Quote_Nodes.sum())==int(v["surface"].Fitted_Quote_Nodes),
          "Surface node count mismatch")
    check(int(frames["dists"].Segment_Count.sum())==int(v["dist"].Density_Segments),"Density segment count mismatch")
    close(frames["dists"].Left_Tail_Mass_Pct+frames["dists"].Observed_Support_Mass_Pct+
          frames["dists"].Right_Tail_Mass_Pct,100,"Distribution probability mass mismatch")
    compare=frames["surfs"][KEY+["Observed_Support_Probability_Mass","Fitted_ATM_IV_Pct"]].merge(
        frames["dists"][KEY+["Observed_Support_Mass_Pct","Fitted_ATM_IV_Pct"]],on=KEY,validate="one_to_one")
    close(compare.Observed_Support_Probability_Mass*100,compare.Observed_Support_Mass_Pct,"Surface/density mass mismatch")
    close(compare.Fitted_ATM_IV_Pct_x,compare.Fitted_ATM_IV_Pct_y,"Surface/density ATM IV mismatch")
    compare=frames["audit"][KEY+["Tail_Moment_Compatible"]].merge(
        frames["dists"][KEY+["Tail_Moment_Compatible_Within_Tolerance"]],on=KEY,validate="one_to_one")
    check(compare.Tail_Moment_Compatible.map(flag).eq(compare.Tail_Moment_Compatible_Within_Tolerance.map(flag)).all(),
          "Boundary compatibility flags disagree")
    a=frames["audit"]
    review=a.loc[~a.Tail_Moment_Compatible.map(flag)].copy()
    check(len(review)==int(v["tail"].Boundary_Moment_Review_Maturities) and
          n-len(review)==int(v["tail"].Boundary_Moment_Compatible_Maturities)==int(v["dist"].Tail_Moment_Compatible_Maturities),
          "Boundary audit count mismatch")
    r,p=frames["risk"],frames["probs"]
    check(len(r)==int(v["tail"].Risk_Requests) and len(p)==int(v["tail"].Probability_Requests),"Risk request count mismatch")
    check(r.groupby(KEY).size().eq(3).all() and set(r.Confidence_Pct)=={90.,95.,99.},"Risk confidence coverage mismatch")
    review_keys=set(review[KEY].itertuples(index=False,name=None))
    for t,status in ((r,"Risk_Status"),(p,"Probability_Status")):
        expected=np.array([tuple(k) in review_keys for k in t[KEY].itertuples(index=False,name=None)])
        check(np.array_equal(t[status].str.startswith("Withheld").to_numpy(),expected),"Review exclusions inconsistent")
    check(int(r.Risk_Status.eq("Identified on observed support").sum())==int(v["tail"].Identified_Risk_Requests)
          and int(r.Risk_Status.str.startswith("Withheld").sum())==int(v["tail"].Withheld_Risk_Requests)
          and int(r.Risk_Status.eq("Bounded by left-tail mass and mean").sum())==int(v["tail"].Bounded_Left_Tail_Risk_Requests)
          and int(r.Risk_Status.str.startswith("Unresolved").sum())==int(v["tail"].Other_Unresolved_Risk_Requests),
          "Risk status counts disagree")
    check(int(p.Probability_Status.str.startswith("Withheld").sum())==int(v["tail"].Withheld_Probability_Requests),
          "Probability exclusion count mismatch")
    ivs,ds=frames["ivsel"],frames["dsel"]
    check(not ivs.Target_Maturity_Days.duplicated().any() and not ds.Target_Maturity_Days.duplicated().any(),"Duplicate target maturity")
    s=ivs[KEY+["Target_Maturity_Days","ATM_IV_Pct","Put_Minus_Call_25Delta_IV_PP"]].merge(
        ds,on=KEY+["Target_Maturity_Days"],validate="one_to_one").sort_values("Target_Maturity_Days")
    check(len(s)==len(ivs)==len(ds)==int(v["tail"].Selected_Maturities)==int(v["dist"].Selected_Maturities)
          ==int(v["surface"].Selected_Maturities_Fitted),"Selected maturity counts mismatch")
    risk=s[KEY+["Target_Maturity_Days","Left_Tail_Mass_Pct"]].merge(r,on=KEY,validate="one_to_many").sort_values(["Target_Maturity_Days","Confidence_Pct"])
    check(len(risk)==3*len(s),"Selected risk count mismatch")
    for conf,qcol in ((95,"Q05_Spot_Return_Pct"),(99,"Q01_Spot_Return_Pct")):
        t=risk[risk.Confidence_Pct.eq(conf)].merge(s[KEY+[qcol]],on=KEY,validate="one_to_one")
        identified=t.Risk_Status.eq("Identified on observed support")
        close(t.loc[identified,"VaR_Lower_Loss_Pct"],-t.loc[identified,qcol],"Distribution quantile versus risk mismatch")
        close(t.loc[identified,"VaR_Upper_Loss_Pct"],-t.loc[identified,qcol],"Distribution quantile versus risk mismatch")
    probs=s[KEY+["Target_Maturity_Days"]].merge(p,on=KEY,validate="one_to_many")
    return v,frames,s,risk,probs,review,paths,hashes


def fmt(value, digits=2):
    if isinstance(value,(float,np.floating)):
        return "—" if not np.isfinite(value) else f"{value:.{digits}f}"
    return str(value)


def table_md(df):
    head=list(df.columns)
    rows=["| "+" | ".join(str(c) for c in head)+" |","| "+" | ".join("---" for _ in head)+" |"]
    rows += ["| "+" | ".join(fmt(v).replace("|","\\|").replace("\n"," ") for v in row)+" |" for row in df.itertuples(index=False,name=None)]
    return "\n".join(rows)


def image_bytes(fig):
    buf=io.BytesIO()
    fig.savefig(buf,format="png",dpi=160,bbox_inches="tight",facecolor="white")
    plt.close(fig)
    return buf.getvalue()


def make_charts(s,risk):
    fig,ax=plt.subplots(figsize=(8.8,4.3))
    t=s.Days_To_Expiration
    ax.plot(t,s.Fitted_ATM_IV_Pct,"o-",color="#255c83",label="Fitted ATM IV")
    ax.plot(t,s.ATM_IV_Pct,"x--",color="#909aa5",label="Unsmoothed ATM IV")
    ax.set(xlabel="Actual calendar days to expiration",ylabel="Annualised volatility (%)",title="SPXW term structure at selected maturities")
    ax.grid(alpha=.2);ax.legend();fig.tight_layout()
    term=image_bytes(fig)
    selected=risk[risk.Confidence_Pct.eq(99)].sort_values("Days_To_Expiration")
    x=np.arange(len(selected));fig,ax=plt.subplots(figsize=(8.8,4.3))
    identified=selected.Risk_Status.eq("Identified on observed support")
    ax.bar(x-.2,selected.Expected_Shortfall_Lower_Loss_Pct.where(identified),.4,label="Fitted surface",color="#255c83")
    ax.bar(x+.2,selected.ATM_Lognormal_ES_Loss_Pct,.4,label="ATM lognormal",color="#a7b6bf")
    ax.set_xticks(x,[f"{int(t)}D" for t in selected.Target_Maturity_Days])
    ax.set(title="99% risk-neutral expected shortfall",xlabel="Target maturity (actual dates reported in table)",ylabel="Loss (% of snapshot spot)")
    ax.grid(axis="y",alpha=.2);ax.legend();fig.tight_layout()
    return {"spxw_case_study_term.png":term,"spxw_case_study_es.png":image_bytes(fig)}


def report_sections(v,f,s,risk,probs,review):
    m=v["meta"];ts=pd.to_datetime(m.Snapshot_Timestamp_UTC,utc=True)
    c,e,iv,sf,d,tr=[v[k] for k in ("chain","economic","iv","surface","dist","tail")]
    counts=pd.DataFrame([
        ("Potential option records",int(c.Potential_Option_Records)),("Candidate two-sided quotes",int(c.Candidate_Quotes)),
        ("Matched call/put pairs",int(e.Matched_Pairs)),("Solved midpoint IVs",int(iv.Mid_IV_Solved)),
        ("Fitted OTM quote nodes",int(sf.Fitted_Quote_Nodes)),("Fitted maturities",int(sf.Fitted_Maturities)),
        ("Calendar checks passed",f"{int(sf.Calendar_Pairs_Passed)}/{int(sf.Calendar_Pairs_Checked)}"),
        ("Quantiles recovered on observed support",f"{int(d.Observed_Support_Quantiles)}/{int(d.Quantile_Requests)}"),
        ("Tail-compatible maturities",f"{int(tr.Boundary_Moment_Compatible_Maturities)}/{int(tr.Maturities)}"),
        ("Identified / bounded / withheld risk requests",
         f"{int(tr.Identified_Risk_Requests)} / {int(tr.Bounded_Left_Tail_Risk_Requests)} / {int(tr.Withheld_Risk_Requests)}"),
    ],columns=["Stage or check","Result"])
    summary=s[["Target_Maturity_Days","Expiration_Date","Days_To_Expiration","Fitted_ATM_IV_Pct",
               "Put_Minus_Call_25Delta_IV_PP","Observed_Support_Mass_Pct","Left_Tail_Mass_Pct","Right_Tail_Mass_Pct"]].copy()
    summary.columns=["Target days","Expiry","Actual days","Fitted ATM IV (%)","Raw 25Δ put–call IV (pp)","Observed mass (%)","Left tail (%)","Right tail (%)"]
    rr=risk[risk.Confidence_Pct.isin([95.,99.])].copy()
    rr["VaR (%)"]=rr.apply(lambda x:fmt(x.VaR_Lower_Loss_Pct) if np.isclose(x.VaR_Lower_Loss_Pct,x.VaR_Upper_Loss_Pct) else f"{fmt(x.VaR_Lower_Loss_Pct)} – {fmt(x.VaR_Upper_Loss_Pct)}",axis=1)
    rr["ES (%)"]=rr.apply(lambda x:fmt(x.Expected_Shortfall_Lower_Loss_Pct) if np.isclose(x.Expected_Shortfall_Lower_Loss_Pct,x.Expected_Shortfall_Upper_Loss_Pct) else f"{fmt(x.Expected_Shortfall_Lower_Loss_Pct)} – {fmt(x.Expected_Shortfall_Upper_Loss_Pct)}",axis=1)
    for col in ("VaR (%)","ES (%)"):
        rr.loc[rr.Risk_Status.str.startswith(("Withheld","Unresolved")),col]="Not reported"
    rr["ES_multiple"]=np.where(rr.Risk_Status.eq("Identified on observed support"),
                               rr.Expected_Shortfall_Lower_Loss_Pct/rr.ATM_Lognormal_ES_Loss_Pct,np.nan)
    risk_table=rr[["Target_Maturity_Days","Confidence_Pct","VaR (%)","ES (%)","ATM_Lognormal_VaR_Loss_Pct",
                   "ATM_Lognormal_ES_Loss_Pct","ES_multiple","Risk_Status"]].copy()
    risk_table.columns=["Target days","Confidence (%)","Fitted VaR (%)","Fitted ES (%)","ATM VaR (%)","ATM ES (%)","ES multiple","Status"]
    p=probs[probs.Spot_Return_Threshold_Pct.isin([-20,-10,-5])].copy()
    p["Fitted probability (%)"]=p.apply(lambda x:
        ("Withheld" if not np.isfinite(x.Probability_At_Or_Below_Lower_Pct) else
         f"{x.Probability_At_Or_Below_Lower_Pct:.5f}" if np.isclose(x.Probability_At_Or_Below_Lower_Pct,x.Probability_At_Or_Below_Upper_Pct,atol=1e-10,rtol=0) else
         f"[{x.Probability_At_Or_Below_Lower_Pct:.5f}, {x.Probability_At_Or_Below_Upper_Pct:.5f}]"),axis=1)
    p["ATM probability (%)"]=p.ATM_Lognormal_CDF_Pct.map(lambda x:f"{x:.5f}" if np.isfinite(x) else "—")
    probability=p[["Target_Maturity_Days","Spot_Return_Threshold_Pct","Fitted probability (%)","ATM probability (%)"]].copy()
    probability.columns=["Target days","Decline threshold (%)","Fitted probability (%)","ATM probability (%)"]
    review_table=review[["Expiration_Date","Days_To_Expiration","Review_Reason","Right_Tail_Mass_Pct","Right_Boundary_Call_Normalized"]].copy()
    review_table["Right_Boundary_Call_Normalized"]=review_table.Right_Boundary_Call_Normalized.map(lambda x:f"{x:.8g}")
    review_table.columns=["Expiry","Actual days","Review reason","Right mass (%)","Normalized boundary call"]
    longest=s.iloc[-1]
    last=rr[(rr.Target_Maturity_Days==longest.Target_Maturity_Days)&rr.Confidence_Pct.eq(99)].iloc[0]
    share=100*float(longest.Left_Tail_Mass_Pct)/1.0
    identified=last.Risk_Status=="Identified on observed support"
    conclusion=(f"At the {int(longest.Target_Maturity_Days)}-day target ({int(longest.Days_To_Expiration)} actual days), "
                f"99% fitted Expected Shortfall is {last.Expected_Shortfall_Lower_Loss_Pct:.2f}% versus "
                f"{last.ATM_Lognormal_ES_Loss_Pct:.2f}% under constant ATM volatility "
                f"({last.ES_multiple:.2f} times the benchmark). About {share:.2f}% of the worst 1% probability mass "
                "comes from below the lowest observed strike, so the result depends materially on the fitted boundary moment."
                if identified else "The longest selected maturity has a bounded or withheld 99% risk estimate; no point estimate is asserted.")
    zero=int(f["probs"].Probability_Status.eq("Left tail at zero").sum())
    sections=[
        ("Scope and provenance",[
            ("p",f"One Cboe SPXW market snapshot at {ts.strftime('%Y-%m-%d %H:%M UTC')}; SPX {float(m.Spot_Price):,.4f}. This case study follows, but is separate from, the 2020–2025 historical and frozen forecasting experiment. Individual quote freshness verified: {flag(m.Quote_Freshness_Verified)}."),
            ("p",f"Source file SHA256: {m.SHA256}. The hash identifies the recorded raw export; this report does not authenticate the provider or quote timestamps.")]),
        ("Data and numerical validation",[
            ("p","Calls and puts were reconciled on expiry and strike. Discount factors and forwards were estimated from parity, not supplied by a risk-free curve. Midpoint implied volatility was inverted and quality-screened; a C1 piecewise-quadratic normalized call fit imposed local bounds, strike convexity and checked calendar overlaps."),
            ("table",counts),
            ("p",f"Mean absolute midpoint adjustment: {sf.Midpoint_Mean_Absolute_Adjustment_Points:.5f} index points. Maximum ES put-identity discrepancy (normalized): {tr.Max_ES_Put_Identity_Error_Normalized:.3g}. Calendar consistency applies only to tested overlapping strike ranges under deterministic proportional carry.")]),
        ("Term structure, skew and probability coverage",[
            ("p","ATM means forward-ATM. The 25-delta skew is the unsmoothed OTM smile's put IV minus call IV; the term structure uses the constrained fit. Probability mass outside observed support is retained, not renormalised."),
            ("table",summary),("image",("spxw_case_study_term.png","ATM term structure at selected maturities"))]),
        ("Risk-neutral downside risk",[
            ("p","VaR is the loss at a lower return quantile. Expected Shortfall integrates the worst probability mass, using the fitted left-tail first moment and observed density where possible. These are spot-relative terminal losses under the risk-neutral measure, not real-world forecasts or backtested portfolio losses."),
            ("table",risk_table),("p",conclusion),
            ("image",("spxw_case_study_es.png","99% expected shortfall relative to the ATM lognormal benchmark")),
            ("p","Threshold probabilities below use the fitted CDF inside support and moment bounds outside support. A displayed zero for the lognormal can be a small rounded probability. Bounds constrain missing-tail shapes conditional on estimated moments; they are not sampling confidence intervals."),
            ("table",probability)]),
        ("Limitations and exclusions",[
            ("p",f"{len(review)} maturities failed boundary compatibility and all associated full-distribution risk/probability results were withheld. No arbitrary tail repair was applied. The original fit and all upstream outputs remain intact."),
            ("table",review_table),
            ("p",f"{zero} threshold requests fall in fitted left tails with zero first moment. Such a degenerate tail reflects the fitted boundary constraints, not separately observed evidence of an index collapse. Deep-tail prices, fitted slopes and regularisation can materially change these estimates."),
            ("p","No extrapolation beyond observed strike support, no global no-arbitrage certification, no independent quote timestamp verification, no cross-snapshot robustness test and no physical-probability calibration. Fit compatibility does not mean unique identification from the quote intervals. Results are descriptive of this single snapshot and should not be presented as trade recommendations or profitable strategy evidence."),
            ("p","Before releasing the repository, verify source attribution, redistribution permissions and the contents of embedded outputs. The historical study and synthetic pricing experiments remain distinct from this cross-sectional options case study.")]),
        ("Reproducibility",[
            ("p","This appendix is assembled from the saved, reconciled outputs of milestones 6C.2–6C.6. No existing research data were rewritten and no models were re-estimated."),
            ("p","Inputs: "+", ".join(FILES.values())+".")])
    ]
    return sections,conclusion


def render_sections(sections,images):
    out=[];md=["# SPXW market-implied volatility and tail risk",""]
    for heading,blocks in sections:
        out.append(f'<section class="case-panel"><h2>{html.escape(heading)}</h2>')
        md.extend([f"## {heading}",""])
        for kind,obj in blocks:
            if kind=="p":
                out.append("<p>"+html.escape(obj)+"</p>");md.extend([obj,""])
            elif kind=="table":
                if obj.empty:
                    out.append("<p>None.</p>");md.extend(["None.",""])
                else:
                    out.append('<div class="case-table">'+obj.to_html(index=False,escape=True,border=0,float_format=lambda x:fmt(x))+'</div>')
                    md.extend([table_md(obj),""])
            elif kind=="image":
                filename,caption=obj
                uri="data:image/png;base64,"+base64.b64encode(images[filename]).decode("ascii")
                out.append(f'<figure><img src="{uri}" alt="{html.escape(caption,quote=True)}"><figcaption>{html.escape(caption)}</figcaption></figure>')
                md.extend([f"![{caption}]({filename})",""])
        out.append("</section>")
    return "".join(out),"\n".join(md)


CSS="""
.case-study{color:#22364a;line-height:1.6;font:14px/1.6 'Segoe UI',Arial,sans-serif}
.case-study .case-panel{background:white;border:1px solid #dbe3ea;border-radius:9px;padding:22px;margin:0 0 18px}
.case-study h2{font-size:21px;letter-spacing:-.02em;color:#17354b;margin:0 0 13px}
.case-study p{margin:10px 0;overflow-wrap:anywhere}
.case-study .case-table{overflow:auto;margin:16px 0}
.case-study table{border-collapse:collapse;width:100%;font-size:13px;white-space:nowrap}
.case-study td,.case-study th{padding:8px 12px;border-bottom:1px solid #dfe7ed;text-align:right}
.case-study td:first-child,.case-study th:first-child{text-align:left}
.case-study th{background:#eaf1f5;font-weight:600}
.case-study tr:nth-child(even){background:#f7f9fb}
.case-study figure{margin:18px 0;text-align:center}
.case-study img{max-width:100%;height:auto}
.case-study figcaption{font-size:12px;color:#587183}
"""


def build_dashboard(body,conclusion,dashboard_output,paths,run_name):
    """Reuse the original historical builder without changing its file."""
    import build_research_dashboard as old
    if not re.fullmatch(r"[A-Za-z0-9_-]+",run_name):
        fail("Pass the sensitivity run directory name, not a path")
    run=old.RUNS/run_name
    old.USED.clear();old.NOTES.clear()
    for name,col in [("baseline_reproduction.csv","Passed"),("sensitivity_control_checks.csv","Passed"),
                     ("original_file_integrity.csv","Unchanged")]:
        data=old.read(run/name,[col])
        check(not data.empty and data[col].map(flag).all(),f"Historical sensitivity validation failed: {name}")
    robust,source=old.primary_event_results()
    executive=old.executive_summary_tab(run,robust,source)
    # Replace exact legacy deferred descriptions in the known previous builder.
    # No original Python or HTML is modified.
    executive=executive.replace("live SPX smile/skew and implied distributions remain deferred.",
        "the separately dated SPXW market-snapshot case study is now included.")
    executive+=old.card("Market-implied downside risk",f"<p>{old.escape(conclusion)}</p>",
        detail="Single snapshot; conditional fitted risk-neutral results, not forecasts.",wide=True)
    options=old.options_tab().replace(
        'Live SPX implied-volatility smiles, skew and risk-neutral distributions are deferred until a usable two-sided market snapshot is available.',
        'The separate SPXW market snapshot tab now includes implied volatility, constrained distributions and tail-risk results.')
    integrity=old.integrity_tab(run).replace(
        "Live SPX option-chain validation awaits eligible two-sided quotes.",
        "SPXW snapshot analysis is complete with documented boundary exclusions; individual quote timing and global no-arbitrage remain uncertified.")
    for path in paths.values():
        old.USED.add(path.resolve().relative_to(old.ROOT).as_posix())
    sections=[("summary","Executive summary",executive),("markets","Markets",old.market_tab()),
        ("regimes","Macro regimes",old.regime_tab()),("events","Announcement studies",old.event_tab(robust,source)),
        ("forecasts","Forecasting & strategies",old.forecasting_tab(run)),("options","Volatility & options",options),
        ("market-options","SPXW market snapshot",f'<style>{CSS}</style><div class="section-intro"><h2>SPXW market snapshot</h2><p>Separate cross-sectional options case study; snapshot date recorded below.</p></div><div class="case-study">{body}</div>'),
        ("integrity","Research integrity",integrity)]
    if re.search(r"remain deferred|are deferred until a usable|awaits eligible two-sided", "\n".join(b for _,_,b in sections),re.I):
        fail("Legacy deferred-option text still present; inspect original builder version")
    tmp=dashboard_output.with_suffix(".tmp.html")
    old.render(sections,tmp,run)
    full=tmp.read_text(encoding="utf-8").replace(
        "US cross-asset markets · 2020–2025 · Historical research and frozen forecasting evaluation",
        "US cross-asset markets · 2020–2025 historical study · Separate SPXW market snapshot").replace(
        "Historical and hypothetical analysis, not live trading signals.",
        "Historical research, hypothetical experiments and a dated SPXW snapshot; not live trading signals.")
    tmp.write_text(full,encoding="utf-8");tmp.replace(dashboard_output)
    return len(sections)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--input-dir",type=Path,default=ROOT/"data"/"processed")
    ap.add_argument("--report-dir",type=Path,default=ROOT/"reports"/"options")
    ap.add_argument("--dashboard",action="store_true",help="Also create enhanced historical dashboard (requires original dashboard builder and its inputs)")
    ap.add_argument("--sensitivity-run",default="20261226T215350Z_c516ff8e")
    args=ap.parse_args()
    print("MILESTONE 6C.7 - MARKET OPTIONS RESEARCH INTEGRATION")
    v,f,s,r,p,review,paths,hashes=load(args.input_dir)
    sections,conclusion=report_sections(v,f,s,r,p,review)
    images=make_charts(s,r)
    body,md=render_sections(sections,images)
    args.report_dir.mkdir(parents=True,exist_ok=True)
    for name,data in images.items():
        (args.report_dir/name).write_bytes(data)
    markdown=args.report_dir/"SPXW_Market_Options_Case_Study.md"
    report=args.report_dir/"SPXW_Market_Options_Case_Study.html"
    markdown.write_text(md,encoding="utf-8")
    report.write_text(f"""<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>SPXW market options case study</title>
<style>body{{margin:0;background:#f3f6f8}}header{{background:#10233c;color:white;padding:30px max(22px,calc((100vw - 1160px)/2));font-family:Segoe UI,Arial,sans-serif}}header h1{{margin:0;font-size:clamp(25px,4vw,38px)}}main{{max-width:1160px;margin:auto;padding:22px}}{CSS}</style>
</head><body><header><h1>SPXW market-implied volatility and tail risk</h1><p>Event-Driven Macro Analysis Project · Separate market snapshot case study</p></header>
<main class="case-study">{body}</main></body></html>""",encoding="utf-8")
    print("Snapshot:",v["meta"].Snapshot_Timestamp_UTC)
    print("Cross-stage validation: PASS")
    print("Maturities:",len(f["dists"]))
    print("Selected maturities:",len(s))
    print("Boundary review exclusions:",len(review))
    print("Selected risk requests:",len(r))
    print("Identified selected risk requests:",int(r.Risk_Status.eq("Identified on observed support").sum()))
    print("Case study HTML:",report)
    print("Report appendix:",markdown)
    print("Charts:",len(images))
    if args.dashboard:
        check(args.input_dir.resolve()==(ROOT/"data"/"processed").resolve(),"--dashboard requires the project processed directory")
        dest=ROOT/"reports"/"dashboard"/"event_driven_macro_dashboard_with_options.html"
        count=build_dashboard(body,conclusion,dest,paths,args.sensitivity_run)
        print("Enhanced dashboard:",dest)
        print("Research sections:",count)
    else:
        print("Enhanced dashboard: not requested (use --dashboard)")
    check(all(sha(paths[k])==h for k,h in hashes.items()),"Source input changed")
    print("Source tables checked:",len(paths))
    print("Original research datasets modified: False")
    print("Original dashboard overwritten: False")
    print("Quote freshness verified:",flag(v["meta"].Quote_Freshness_Verified))
    print("Global no-arbitrage certified: False")
    print("6C.7 integration complete.")


if __name__=="__main__":
    main()

"""Build an offline, interactive research dashboard from saved project outputs.

Save in Work_Project/src. Install Plotly in the existing environment, then run:
    python src/build_research_dashboard.py

No model fitting, downloads, or changes to original research datasets.
The HTML report embeds Plotly locally and can be opened offline.
"""
from pathlib import Path
import argparse
import html
import math
import re

import pandas as pd
import numpy as np

try:
    import plotly.graph_objects as go
    from plotly.offline import get_plotlyjs
    from plotly.io import to_html
except ImportError:
    raise SystemExit("Install Plotly first: python -m pip install plotly")


ROOT = Path(__file__).resolve().parents[1]
PROCESSED = ROOT / "data" / "processed"
RUNS = ROOT / "data" / "audit" / "vix_sensitivity" / "runs"
DEFAULT_RUN = "20261226T215350Z_c516ff8e"
ASSETS = ["SPY", "QQQ", "TLT", "GLD", "USO", "UUP"]
COLORS = ["#2c6ed5", "#7161bb", "#168980", "#b68a25", "#cc6844", "#596a83"]
ORIGINAL = "#7b8da5"
RECONCILED = "#168980"
REGIME_COLORS = {
    "Goldilocks": "#168980", "Overheating": "#d29535",
    "Stagflation": "#bd5a57", "Disinflationary Slowdown": "#527cc4",
    "Mixed or Flat": "#8795a7", "Insufficient Data": "#c6cdd6",
}
NOTES = []
USED = set()


def escape(value):
    return html.escape(str(value), quote=True)


def read(path, required=()):
    if not path.is_file():
        raise FileNotFoundError(path)
    frame = pd.read_csv(path)
    missing = set(required) - set(frame.columns)
    if missing:
        raise ValueError(f"{path.name}: missing required columns {sorted(missing)}")
    USED.add(path.relative_to(ROOT).as_posix())
    return frame


def optional(path, required=()):
    try:
        return read(path, required)
    except (FileNotFoundError, ValueError, pd.errors.ParserError) as exc:
        NOTES.append(f"{path.name}: {exc}")
        return None


def locate(required, predicate=None, exclude=()):
    """Identify an optional result by verified columns and a row-level rule.

    If several saved analyses match, do not silently select or mix them.
    """
    matches = []
    for path in sorted(PROCESSED.glob("*.csv")):
        if any(word in path.stem.lower() for word in exclude):
            continue
        try:
            if not set(required).issubset(pd.read_csv(path, nrows=0).columns):
                continue
            frame = pd.read_csv(path)
            if predicate is None or predicate(frame):
                matches.append((path, frame))
        except (OSError, ValueError, pd.errors.ParserError, pd.errors.EmptyDataError):
            continue
    if len(matches) != 1:
        detail = ", ".join(p.name for p, _ in matches) or "no matching dataset"
        NOTES.append(f"Optional dataset ({', '.join(required)}): {detail}")
        return None, None
    path, frame = matches[0]
    USED.add(path.relative_to(ROOT).as_posix())
    return frame, path.name


def format_value(value, digits=4):
    if pd.isna(value):
        return "—"
    if isinstance(value, (float, np.floating)):
        if not math.isfinite(float(value)):
            return "—"
        return f"{value:,.{digits}f}"
    if isinstance(value, (int, np.integer)) and not isinstance(value, (bool, np.bool_)):
        return f"{value:,}"
    return escape(value)


def table(frame, digits=4):
    head = "".join(f"<th>{escape(str(c).replace('_', ' '))}</th>" for c in frame.columns)
    rows = []
    for record in frame.itertuples(index=False, name=None):
        rows.append("<tr>" + "".join(f"<td>{format_value(v, digits)}</td>" for v in record) + "</tr>")
    return '<div class="table-wrap"><table><thead><tr>' + head + '</tr></thead><tbody>' + "".join(rows) + "</tbody></table></div>"


def chart(fig, y_title="", height=360, left=65):
    fig.update_layout(
        template="plotly_white", height=height, autosize=True,
        paper_bgcolor="white", plot_bgcolor="white",
        font=dict(family="Inter, Segoe UI, Arial, sans-serif", size=12, color="#26384c"),
        margin=dict(l=left, r=25, t=20, b=75),
        legend=dict(orientation="h", yanchor="top", y=-0.19, x=0),
        hovermode="x unified",
        xaxis=dict(gridcolor="#edf1f5", zeroline=False, automargin=True),
        yaxis=dict(title=y_title, gridcolor="#edf1f5", zerolinecolor="#c7d1dc", automargin=True),
    )
    return to_html(
        fig, full_html=False, include_plotlyjs=False,
        config={"responsive": True, "displaylogo": False, "scrollZoom": False,
                "modeBarButtonsToRemove": ["lasso2d", "select2d"]},
    )


def line(frame, x, fields, y_title="", height=360):
    fig = go.Figure()
    for idx, (col, label) in enumerate(fields):
        fig.add_trace(go.Scatter(
            x=frame[x], y=frame[col], name=label, mode="lines",
            connectgaps=False, line=dict(width=1.7, color=COLORS[idx % len(COLORS)])
        ))
    return chart(fig, y_title, height)


def bars(frame, x, columns, y_title="", height=360):
    fig = go.Figure()
    for idx, (column, label) in enumerate(columns):
        fig.add_trace(go.Bar(x=frame[x], y=frame[column], name=label,
                             marker_color=[ORIGINAL, RECONCILED, "#2c6ed5"][idx % 3]))
    fig.update_layout(barmode="group")
    return chart(fig, y_title, height)


def card(title, body, source="", detail="", wide=False):
    return (
        '<article class="panel' + (' wide' if wide else '') + '">'
        f"<h3>{escape(title)}</h3>"
        + (f'<p class="detail">{escape(detail)}</p>' if detail else "")
        + body
        + (f'<p class="source">Source: {escape(source)}</p>' if source else "")
        + "</article>"
    )


def unavailable(title, detail):
    return card(title, f'<p class="missing">{escape(detail)}</p>')


def section(title, subtitle, contents):
    return f'<div class="section-intro"><h2>{escape(title)}</h2><p>{escape(subtitle)}</p></div><div class="grid">' + "".join(contents) + "</div>"


def kpi(label, value, context):
    return f'<div class="kpi"><span>{escape(label)}</span><strong>{escape(value)}</strong><small>{escape(context)}</small></div>'


def market_tab():
    returns = read(PROCESSED / "market_returns.csv",
                   ["Date"] + [f"{a}_Cumulative_Return" for a in ASSETS])
    dates = pd.to_datetime(returns["Date"])
    returns = returns.assign(Date=dates.dt.strftime("%Y-%m-%d")).sort_values("Date")
    performance = read(PROCESSED / "annualised_performance.csv",
                       ["Asset", "CAGR", "Annualised_Volatility"])
    top = performance.loc[performance["CAGR"].idxmax()]
    entry = '<div class="kpis wide">' + "".join([
        kpi("Research window", f"{dates.min().year}–{dates.max().year}", "Historical market observations"),
        kpi("Trading dates", f"{len(returns):,}", "Common market calendar"),
        kpi("Assets", str(len(ASSETS)), "Equity, bonds, gold, oil and dollar ETFs"),
        kpi("Highest sample CAGR", f"{top['CAGR']:.2f}%", str(top["Asset"])),
    ]) + '</div>'
    items = [entry, card("Cumulative asset returns", line(returns, "Date",
             [(a + "_Cumulative_Return", a) for a in ASSETS], "Return (%)", 400),
             "market_returns.csv", "Total-return series as stored in the original research dataset.", True)]
    show = ["Asset", "Cumulative_Return", "CAGR", "Annualised_Volatility", "Return_Volatility_Ratio"]
    items += [card("Annualised performance", table(performance[[c for c in show if c in performance.columns]], 2),
                   "annualised_performance.csv", "Return-to-volatility ratio is not a risk-free-rate-adjusted Sharpe ratio.")]
    corr_path = PROCESSED / "daily_correlation_matrix.csv"
    try:
        corr = pd.read_csv(corr_path, index_col=0).loc[ASSETS, ASSETS]
        USED.add(corr_path.relative_to(ROOT).as_posix())
        fig = go.Figure(go.Heatmap(z=corr.to_numpy(), x=ASSETS, y=ASSETS,
                                  zmin=-1, zmax=1, zmid=0, colorscale="RdBu",
                                  reversescale=False, text=np.round(corr.to_numpy(), 2),
                                  texttemplate="%{text}", colorbar=dict(title="Corr.")))
        items.append(card("Daily cross-asset correlation", chart(fig, height=385), corr_path.name))
    except (FileNotFoundError, KeyError, ValueError) as exc:
        NOTES.append(f"{corr_path.name}: {exc}")
    for name, suffix, title, unit in [
        ("daily_drawdowns.csv", "_Drawdown", "Drawdown history", "Drawdown (%)"),
        ("rolling_volatility.csv", "_Volatility_21D", "21-day rolling volatility", "Volatility (%)"),
    ]:
        df = optional(PROCESSED / name, ["Date"] + [a + suffix for a in ASSETS])
        if df is not None:
            items.append(card(title, line(df.sort_values("Date"), "Date",
                              [(a + suffix, a) for a in ASSETS], unit, 370), name, wide=True))
    return section("Cross-asset markets", "Performance, risk and correlation across the six historical instruments.", items)


def regime_tab():
    df = read(PROCESSED / "macro_regimes.csv",
              ["Date", "CPI_YoY_Pct", "GDP_Nominal_YoY_Pct", "Macro_Regime"])
    df = df.sort_values("Date")
    counts = df["Macro_Regime"].value_counts().rename_axis("Regime").reset_index(name="Trading_Days")
    counts["Share_Pct"] = 100 * counts["Trading_Days"] / len(df)
    fig = go.Figure(go.Bar(x=counts["Trading_Days"], y=counts["Regime"], orientation="h",
                           marker_color=[REGIME_COLORS.get(r, "#8795a7") for r in counts["Regime"]],
                           text=counts["Trading_Days"], textposition="auto"))
    fig.update_yaxes(autorange="reversed")
    fig.update_xaxes(title_text="Trading days")
    items = [
        card("Growth and inflation", line(df, "Date", [("CPI_YoY_Pct", "CPI YoY"),
              ("GDP_Nominal_YoY_Pct", "Nominal GDP YoY")], "Growth (%)", 380),
             "macro_regimes.csv", "Nominal GDP and inflation momentum underpin project-defined regimes; these are not official recession classifications.", True),
        card("Regime distribution", chart(fig, height=390, left=145), "macro_regimes.csv"),
        card("Regime coverage", table(counts, 2), "macro_regimes.csv"),
    ]
    if {"Federal_Funds_Rate", "Treasury_10Y_Yield"}.issubset(df.columns):
        items.append(card("Monetary policy and Treasury yield", line(df, "Date",
                          [("Federal_Funds_Rate", "Federal funds rate"), ("Treasury_10Y_Yield", "10-year Treasury yield")],
                          "Rate (%)", 370), "macro_regimes.csv", wide=True))
    ep = optional(PROCESSED / "regime_episode_returns.csv", ["Episode_ID", "Previous_Day_Regime", "Trading_Days"])
    if ep is not None:
        cols = ["Episode_ID", "Previous_Day_Regime", "Start_Date", "End_Date", "Trading_Days"] + [a + "_Episode_Return" for a in ASSETS]
        items.append(card("Regime episodes and compounded asset returns (%)",
                          table(ep[[c for c in cols if c in ep.columns]], 2),
                          "regime_episode_returns.csv", "Episodes use the previous trading day's known regime. Short and long episodes are not directly comparable as annualised performance.", True))
    return section("Macroeconomic regimes", "Initial-vintage macro data aligned to market dates, with lagged regime performance.", items)


def primary_event_results():
    """Find the exact primary family even when saved with other samples.

    Optional diagnostic columns may differ across export versions. The family
    is identified by the seven indicators, six assets, two horizons and 84
    unique primary tests. Never recompute Holm adjustment from a subset.
    """
    keys = ["Indicator", "Asset", "Horizon"]
    needed = keys + ["Coefficient", "Holm_Adjusted_P"]
    indicators = {"AHE", "Core CPI", "GDP", "Headline CPI",
                  "Monetary Policy", "NFP", "Unemployment"}
    horizons = {"Event Day", "Event to T+3"}
    matches = []
    for path in sorted(PROCESSED.glob("*.csv")):
        try:
            headers = pd.read_csv(path, nrows=0).columns
            if not set(needed).issubset(headers):
                continue
            data = pd.read_csv(path)
            frame = data
            sample_columns = [c for c in data.columns if "sample" in c.lower()]
            for column in sample_columns:
                # Primary - No Same-Day Overlap, Primary, or related labels.
                primary = data[column].astype(str).str.contains(
                    r"\bprimary\b", case=False, regex=True, na=False
                )
                if primary.any():
                    frame = data.loc[primary].copy()
                    break
            if (len(frame) != 84 or frame.duplicated(keys).any()
                    or set(frame["Indicator"]) != indicators
                    or set(frame["Asset"]) != set(ASSETS)
                    or set(frame["Horizon"]) != horizons):
                continue
            if any(len(g) != 12 for _, g in frame.groupby("Indicator")):
                continue
            frame["Holm_Adjusted_P"] = pd.to_numeric(frame["Holm_Adjusted_P"], errors="coerce")
            frame["Coefficient"] = pd.to_numeric(frame["Coefficient"], errors="coerce")
            if (not frame["Holm_Adjusted_P"].between(0, 1).all()
                    or not np.isfinite(frame["Coefficient"]).all()):
                continue
            matches.append((path, frame.sort_values(keys).reset_index(drop=True)))
        except (OSError, ValueError, pd.errors.ParserError, pd.errors.EmptyDataError):
            continue
    if not matches:
        NOTES.append("Primary event robustness: exact 84-test family not found. "
                     "Executive summary uses the recorded Milestone 3/4 findings, "
                     "explicitly labelled as terminal-output evidence.")
        return None, None
    anchor = matches[0][1]
    for _, candidate in matches[1:]:
        try:
            pd.testing.assert_frame_equal(anchor[needed], candidate[needed],
                                          check_dtype=False, check_exact=False,
                                          rtol=1e-9, atol=1e-12)
        except AssertionError:
            NOTES.append("Primary event robustness: multiple differing matching families; "
                         "no file chosen. " + ", ".join(p.name for p, _ in matches))
            return None, None
    # Prefer the copy with the fullest set of diagnostic fields.
    path, frame = max(matches, key=lambda pair: len(pair[1].columns))
    USED.add(path.relative_to(ROOT).as_posix())
    return frame, path.name


def finding(title, metric, signal, body, source, caveat=""):
    detail = (f'<div class="finding-metric">{escape(metric)}</div>'
              f'<p class="finding-signal">{escape(signal)}</p>'
              f'<p class="finding-body">{escape(body)}</p>'
              + (f'<p class="finding-caveat">{escape(caveat)}</p>' if caveat else ""))
    return card(title, detail, source)


def executive_summary_tab(run, robust, event_source):
    """Concise evidence-led summary; no new models or parameter selection."""
    corrected = run / "reconciled_vix" / "data" / "processed"
    items = [
        '<article class="panel wide summary-lead"><h3>Main research conclusion</h3>'
        '<p>Economic news is associated with measurable short-horizon market repricing, '
        'but the lagged financial and macroeconomic predictors tested did not produce '
        'convincing, economically useful daily forecasting improvements over simple '
        'benchmarks in the frozen 2025 sample.</p>'
        '<p class="detail">Historical US cross-asset sample, 2020–2025. '
        'Associations are not necessarily causal, and no investment recommendation is implied.</p></article>'
    ]

    # 1. Market correlations, using the existing daily and monthly matrices.
    try:
        matrices = []
        for name in ["daily_correlation_matrix.csv", "monthly_correlation_matrix.csv"]:
            path = PROCESSED / name
            frame = pd.read_csv(path, index_col=0)
            if not set(ASSETS).issubset(frame.index) or not set(ASSETS).issubset(frame.columns):
                raise ValueError(f"{name}: unexpected asset matrix")
            USED.add(path.relative_to(ROOT).as_posix())
            matrices.append(frame)
        daily, monthly = matrices
        items.append(finding("Cross-asset relationships", f"{daily.loc['SPY','QQQ']:+.2f}",
            "SPY / QQQ daily return correlation",
            f"US large-cap and Nasdaq equity ETFs moved very closely together. "
            f"The SPY–TLT relationship changed from {daily.loc['SPY','TLT']:+.2f} at daily frequency "
            f"to {monthly.loc['SPY','TLT']:+.2f} at monthly frequency.",
            "daily_correlation_matrix.csv; monthly_correlation_matrix.csv",
            "Diversification relationships depend on frequency and market conditions; correlation is not causation."))
    except (FileNotFoundError, KeyError, ValueError) as exc:
        NOTES.append(f"Executive summary correlation matrices: {exc}")
        items.append(unavailable("Cross-asset relationships", "Correlation matrices unavailable."))

    # 2. Descriptive regime comparison. Preserve original previous-day labelling.
    macro = read(PROCESSED / "macro_regimes.csv", ["Date", "Macro_Regime"]).sort_values("Date")
    macro["Prior_Regime"] = macro["Macro_Regime"].shift(1)
    cols = [a + "_Daily_Return" for a in ASSETS]
    returns = read(PROCESSED / "market_returns.csv", ["Date"] + cols)
    aligned = macro[["Date","Prior_Regime"]].merge(returns[["Date"]+cols],
                on="Date", validate="one_to_one")
    slowdown = aligned.loc[aligned["Prior_Regime"].eq("Disinflationary Slowdown")]
    gold = macro["Prior_Regime"].eq("Goldilocks")
    episodes = int((gold & ~gold.shift(1, fill_value=False)).sum())
    if not slowdown.empty:
        qqq = slowdown["QQQ_Daily_Return"].mean() * 252
        tlt = slowdown["TLT_Daily_Return"].mean() * 252
        items.append(finding("Macro regimes matter descriptively", f"{qqq:+.1f}%",
            "QQQ annualised arithmetic return during disinflationary slowdown",
            f"In this regime QQQ and TLT behaved differently: TLT returned {tlt:+.1f}% annualised "
            f"over {len(slowdown)} classified trading days. Goldilocks had only "
            f"{int(gold.sum())} trading days across {episodes} episodes.",
            "macro_regimes.csv; market_returns.csv (previous-day regime; mean daily return × 252)",
            "These are conditional historical averages, not achievable strategy returns. Regime episodes are few and labels use nominal GDP momentum."))
    else:
        items.append(unavailable("Macro regimes", "No disinflationary slowdown observations."))

    # 3. Event-study evidence. Fall back only to explicitly recorded research
    # outputs if the primary saved 84-test CSV cannot be located.
    if robust is not None:
        def event_coefficient(indicator, asset):
            row = robust.loc[
                robust["Indicator"].eq(indicator) & robust["Asset"].eq(asset)
                & robust["Horizon"].eq("Event Day")
            ].iloc[0]
            return float(row["Coefficient"]), float(row["Holm_Adjusted_P"])
        cpi, cpi_p = event_coefficient("Headline CPI","UUP")
        gold_beta, gold_p = event_coefficient("Monetary Policy","GLD")
        usd_beta, usd_p = event_coefficient("Monetary Policy","UUP")
        surviving = int((robust["Holm_Adjusted_P"] < .05).sum())
        event_label = event_source
    else:
        # These are the explicitly supplied original terminal results, not
        # invented values or a claimed CSV match.
        cpi, cpi_p = .2135, .0337
        gold_beta, gold_p = -1.5115, .0017
        usd_beta, usd_p = .8577, .0005
        surviving = 6
        event_label = "Recorded primary event-study terminal results (Milestone 3/4); CSV link pending"
    items.append(finding("Inflation and policy announcements", f"{surviving} / 84",
        "Single-indicator hypotheses with Holm-adjusted p < 0.05",
        f"An upside headline CPI surprise was associated with a stronger dollar "
        f"(UUP coefficient {cpi:+.4f}; adjusted p {cpi_p:.4f}). "
        f"A +10 BPS hawkish policy surprise was associated with GLD {gold_beta:+.2f}% "
        f"and UUP {usd_beta:+.2f}% event-day returns (adjusted p {gold_p:.4f} and {usd_p:.4f}).",
        event_label,
        "Labour-market single-indicator findings weakened after joint-release and pandemic sensitivity checks. Daily event windows do not establish causality."))

    # 4. Frozen prediction and econometric evidence.
    models = read(PROCESSED / "daily_macro_model_summary.csv",
                  ["Model","Adjusted_R_Squared","Macro_Joint_Holm_P"])
    model = models.loc[models["Model"].eq("Financial and Macro Conditions")]
    if len(model) != 6:
        raise ValueError("Unexpected common-sample full econometric model count.")
    p_sig = int((model["Macro_Joint_Holm_P"] < .05).sum())
    reg = read(PROCESSED / "regression_test_comparison.csv", ["Asset","Selected_Improvement_Pct"])
    reg_alt = read(corrected / "regression_test_comparison.csv", ["Asset","Selected_Improvement_Pct"])
    best = reg.loc[reg["Selected_Improvement_Pct"].idxmax()]
    best_alt = reg_alt.loc[reg_alt["Selected_Improvement_Pct"].idxmax()]
    items.append(finding("Daily returns are difficult to predict", f"{p_sig} / {len(model)}",
        "Joint macroeconomic significance tests surviving Holm adjustment",
        f"The best full-model adjusted R² was {model['Adjusted_R_Squared'].max():.4f}. "
        f"The largest selected-model RMSE improvement over its benchmark was "
        f"{best['Selected_Improvement_Pct']:.3f}% ({best['Asset']}); "
        f"after VIX reconciliation it was {best_alt['Selected_Improvement_Pct']:.3f}% ({best_alt['Asset']}).",
        "daily_macro_model_summary.csv; original and reconciled regression_test_comparison.csv",
        "An improvement in point-estimate loss is not evidence of statistical or economic forecasting skill."))

    # 5. Actual frozen backtest and the retrospective sensitivity run.
    old = read(PROCESSED / "backtest_test_summary.csv", ["Strategy","Cost_BPS","Cumulative_Return_Pct"])
    new = read(corrected / "backtest_test_summary.csv", ["Strategy","Cost_BPS","Cumulative_Return_Pct"])
    def net(frame,strategy):
        match = frame.loc[frame["Cost_BPS"].eq(10) & frame["Strategy"].eq(strategy),"Cumulative_Return_Pct"]
        if len(match)!=1:
            raise ValueError(f"Expected one 10 BPS result for {strategy}")
        return float(match.iloc[0])
    eq, reg_old, reg_new = net(old,"Equal_Weight_Long"), net(old,"Daily_Regression"), net(new,"Daily_Regression")
    cls_return = net(old,"Daily_Classification")
    items.append(finding("Benchmark beats the daily strategies", f"{eq:+.2f}%",
        "Equal-weight benchmark, 2025 cumulative net return at 10 BPS",
        f"Daily classification returned {cls_return:+.2f}%; daily regression returned "
        f"{reg_old:+.2f}% originally and {reg_new:+.2f}% in the reconciled VIX sensitivity run.",
        "Original and reconciled backtest_test_summary.csv",
        "One frozen test year; simplified costs; original model selection retained. The sensitivity run is retrospective, not a new untouched test."))

    # 6. Historical implied volatility, use only reconciled full sample.
    vol = read(PROCESSED / "vix_6a_final_forecast_comparison.csv",
               ["Version","Sample","Model","MAE","RMSE","Mean_Forecast_Error_PP","Observations"])
    full = vol.loc[vol["Version"].eq("Reconciled") & vol["Sample"].eq("Full Sample")]
    vx = full.loc[full["Model"].eq("VIX")]
    tail = full.loc[full["Model"].astype(str).str.contains("Trailing",case=False)]
    if len(vx)==1 and len(tail)==1:
        v, t = vx.iloc[0], tail.iloc[0]
        items.append(finding("VIX exceeded realised volatility on average", f"{v['Mean_Forecast_Error_PP']:+.2f} pp",
            "Mean reconciled VIX minus subsequent realised volatility",
            f"Across {int(v['Observations']):,} comparable observations, VIX had lower RMSE "
            f"({v['RMSE']:.2f} vs {t['RMSE']:.2f}) but higher MAE "
            f"({v['MAE']:.2f} vs {t['MAE']:.2f}) than trailing realised volatility.",
            "vix_6a_final_forecast_comparison.csv (reconciled full sample)",
            "The positive average spread is consistent with a volatility risk premium but does not establish a tradable premium. SPY is a proxy for SPX, and forward windows overlap."))
    else:
        items.append(unavailable("Implied versus realised volatility", "Reconciled comparison rows not uniquely identified."))

    # 7. Numerical modelling results, explicit recorded evidence.
    items.append(finding("Numerical pricing methods converge", "0.00112",
        "Crank–Nicolson pricing RMSE, both calls and puts",
        "Against analytical Black–Scholes prices, the finite-difference methods passed the stated "
        "pricing tolerance. Antithetic Monte Carlo reduced estimated variance by about 43–50% "
        "in the documented 30- and 365-day convergence cases.",
        "Recorded Monte Carlo and finite-difference validation outputs (Milestones 6E.1–6F)",
        "Synthetic European-option scenarios under Black–Scholes assumptions; live SPX smile/skew and implied distributions remain deferred."))

    base = read(run/"baseline_reproduction.csv",["Passed"])
    controls = read(run/"sensitivity_control_checks.csv",["Passed"])
    files = read(run/"original_file_integrity.csv",["Unchanged"])
    passed = lambda f,c: int(f[c].astype(str).str.lower().eq("true").sum())
    items.append(finding("Research conclusions survive the data audit",
        f"{passed(base,'Passed')} / {len(base)}",
        "Original modelling outputs reproduced",
        f"{passed(controls,'Passed')} of {len(controls)} sensitivity controls passed; "
        f"{passed(files,'Unchanged')} of {len(files)} original files were unchanged. "
        "Replacing the VIX calendar convention did not reverse the principal forecasting conclusion.",
        "7A.5B baseline_reproduction.csv; sensitivity_control_checks.csv; original_file_integrity.csv",
        "Original VIX release-date metadata remain a documented limitation; complete acquisition-to-report reproducibility has not been claimed."))
    return section("Executive summary", "Key evidence and its economic interpretation at a glance.", items)


def event_tab(robust, source):
    cal = read(PROCESSED / "economic_event_calendar.csv", ["Release_Date", "Event_Type"])
    c = cal["Event_Type"].value_counts().rename_axis("Event").reset_index(name="Events")
    items = [card("Economic announcement calendar", bars(c, "Event", [("Events", "Recorded releases")], "Events"),
                  "economic_event_calendar.csv", "CPI, GDP and unemployment releases; policy communications are handled separately."),
             card("Calendar coverage", table(c, 0), "economic_event_calendar.csv")]
    required = ["Indicator", "Asset", "Horizon", "Observations", "Coefficient",
                "HC3_P_Value", "Holm_Adjusted_P", "HAC_P_Value", "LOO_Sign_Stable", "R_Squared"]
    if robust is not None:
        sig = robust.loc[pd.to_numeric(robust["Holm_Adjusted_P"], errors="coerce") < 0.05].sort_values("Holm_Adjusted_P")
        counts = robust.groupby("Indicator").agg(Tests=("Asset", "size"),
                      Holm_Significant=("Holm_Adjusted_P", lambda x: (pd.to_numeric(x, errors="coerce") < .05).sum())).reset_index()
        items.extend([
            card("Hypothesis testing", bars(counts, "Indicator",
                 [("Tests", "Estimated tests"), ("Holm_Significant", "Holm significant")], "Hypotheses", 400),
                 source, "Single-indicator primary event regressions; adjustment covers all 84 planned hypotheses.", True),
            card("Holm-adjusted significant single-indicator findings", table(sig[[c for c in required if c in sig.columns]], 6), source,
                 "Conditional associations, not causal estimates. Labour-market single-indicator effects were sensitive to joint-report and pandemic controls.", True),
        ])
    else:
        items.append(unavailable("Primary event-study robustness",
                                 "The exact 84-row primary regression file could not be identified unambiguously. Its filename will be confirmed before adding this chart."))
    # Joint models may be saved with additional specifications; require unambiguous primary results.
    joint_required = ["Report", "Sample", "Asset", "Predictor", "Horizon", "Coefficient", "P_Value", "Holm_Adjusted_P"]
    joint, joint_source = locate(joint_required,
        lambda f: f["Sample"].eq("Primary").any() and f["Report"].isin(["Inflation", "Labour Market"]).any(),
        exclude=("comparison", "influence"))
    if joint is not None:
        j = joint.loc[joint["Sample"].eq("Primary") & joint["Horizon"].eq("Event Day")].copy()
        if not j.empty and not j.duplicated(["Report", "Asset", "Predictor"]).any():
            items.append(card("Joint announcement models — event day", table(j[joint_required], 5),
                              joint_source, "Headline/core CPI and labour-market release components considered jointly.", True))
    return section("Economic announcement research", "Event-day and multi-day responses to inflation, growth, policy and labour-market news.", items)


def paired_table(orig, rec, metric, label, keys):
    a = orig[keys + [metric]].rename(columns={metric: "Original"})
    b = rec[keys + [metric]].rename(columns={metric: "Reconciled"})
    m = a.merge(b, on=keys, how="outer", validate="one_to_one", indicator=True)
    if not m["_merge"].eq("both").all():
        raise ValueError(f"Unmatched rows in {label}")
    m = m.drop(columns="_merge")
    m["Change"] = m["Reconciled"] - m["Original"]
    return m


def forecasting_tab(run):
    corrected = run / "reconciled_vix" / "data" / "processed"
    items = []
    for kind, metric_name in [("regression", "RMSE"), ("classification", "Brier score")]:
        filename = f"{kind}_test_comparison.csv"
        req = ["Asset", "Selected_Model", "Test_Selected_Loss", "Selected_Improvement_Pct"]
        original, reconciled = read(PROCESSED / filename, req), read(corrected / filename, req)
        data = paired_table(original, reconciled, "Selected_Improvement_Pct", metric_name, ["Asset", "Selected_Model"])
        items.append(card(f"Frozen {kind} improvement vs fixed benchmark",
            bars(data, "Asset", [("Original", "Original"), ("Reconciled", "Reconciled VIX")], "Loss improvement (%)"),
            f"Original and sensitivity {filename}", f"Higher is better; original selection held fixed. Loss = {metric_name}."))
        loss = paired_table(original, reconciled, "Test_Selected_Loss", metric_name, ["Asset", "Selected_Model"])
        items.append(card(f"2025 {kind} losses ({metric_name})", table(loss, 6), filename))
    summary_name = "backtest_test_summary.csv"
    required = ["Strategy", "Cost_BPS", "Cumulative_Return_Pct", "Maximum_Drawdown_Pct"]
    old = read(PROCESSED / summary_name, required)
    new = read(corrected / summary_name, required)
    comparison = paired_table(old, new, "Cumulative_Return_Pct", "strategy returns", ["Strategy", "Cost_BPS"])
    primary = comparison.loc[comparison["Cost_BPS"].eq(10)].copy()
    fig = go.Figure()
    for version, color in [("Original", ORIGINAL), ("Reconciled", RECONCILED)]:
        fig.add_trace(go.Bar(x=primary[version], y=primary["Strategy"].str.replace("_", " "),
                             orientation="h", name=version, marker_color=color))
    fig.update_layout(barmode="group", margin=dict(l=175, r=25, t=20, b=65))
    fig.update_xaxes(title_text="Cumulative net return (%)")
    fig.update_yaxes(autorange="reversed")
    items.append(card("2025 strategy returns at 10 BPS", chart(fig, height=495, left=170),
                      "Original and reconciled backtest_test_summary.csv",
                      "Frozen 2025 evaluation vs retrospective VIX sensitivity; no model reselection.", True))
    fig = go.Figure()
    for strategy, colors in [("Daily_Regression", ("#7b8da5", "#168980")),
                             ("Daily_Classification", ("#7161bb", "#b1a3dd")),
                             ("Equal_Weight_Long", ("#2c6ed5", "#2c6ed5"))]:
        g = comparison.loc[comparison["Strategy"].eq(strategy)].sort_values("Cost_BPS")
        for version, color in zip(["Original", "Reconciled"], colors):
            if strategy == "Equal_Weight_Long" and version == "Reconciled":
                continue
            fig.add_trace(go.Scatter(x=g["Cost_BPS"], y=g[version], mode="lines+markers",
                name=f"{strategy.replace('_',' ')} · {version}", line=dict(color=color, dash="dash" if version=="Reconciled" else "solid")))
    fig.update_xaxes(title_text="Transaction cost (BPS)", tickvals=[0,5,10,25])
    items.append(card("Transaction-cost sensitivity", chart(fig, "Net return (%)", 400), summary_name, wide=True))
    daily = read(PROCESSED / "backtest_test_daily.csv", ["Date", "Strategy", "Cost_BPS", "Equity"])
    alt_daily = read(corrected / "backtest_test_daily.csv", ["Date", "Strategy", "Cost_BPS", "Equity"])
    fig = go.Figure()
    for df, strategy, label, color, dash in [
        (daily, "Equal_Weight_Long", "Equal-weight long", "#2c6ed5", "solid"),
        (daily, "Daily_Classification", "Daily classification", "#7161bb", "solid"),
        (daily, "Daily_Regression", "Regression — original", ORIGINAL, "solid"),
        (alt_daily, "Daily_Regression", "Regression — reconciled VIX", RECONCILED, "dash"),
    ]:
        selected = df.loc[df["Strategy"].eq(strategy) & df["Cost_BPS"].eq(10)].sort_values("Date")
        fig.add_trace(go.Scatter(x=selected["Date"], y=(selected["Equity"]-1)*100,
                                 name=label, mode="lines", line=dict(color=color, dash=dash)))
    items.append(card("2025 cumulative strategy equity — 10 BPS", chart(fig, "Net return (%)", 420),
                      "Original and sensitivity backtest_test_daily.csv", wide=True))
    e = read(PROCESSED / "daily_macro_model_summary.csv", ["Asset", "Model", "Adjusted_R_Squared", "Macro_Joint_Holm_P"])
    c = read(corrected / "daily_macro_model_summary.csv", ["Asset", "Model", "Adjusted_R_Squared", "Macro_Joint_Holm_P"])
    e, c = [f.loc[f["Model"].eq("Financial and Macro Conditions")] for f in (e, c)]
    fit = paired_table(e,c,"Adjusted_R_Squared","econometric adjusted R-squared",["Asset"])
    items.append(card("Full daily econometric model", bars(fit,"Asset",[("Original","Original"),("Reconciled","Reconciled VIX")],"Adjusted R²"),
                      "daily_macro_model_summary.csv", "Full common-sample explanatory models; separate from the frozen forecasting evaluation."))
    joint = paired_table(e,c,"Macro_Joint_Holm_P","macro joint significance",["Asset"])
    items.append(card("Joint macroeconomic significance (Holm p)", table(joint,6), "daily_macro_model_summary.csv"))
    loss_tests = optional(corrected / "final_forecast_loss_tests.csv",
                          ["Forecast_Type","Asset","Candidate_Model","Benchmark_Model","Mean_Differential","P_Value","Holm_Adjusted_P"])
    if loss_tests is not None:
        items.append(card("Reconciled forecast-loss tests", table(loss_tests[["Forecast_Type","Asset","Candidate_Model","Benchmark_Model",
                    "Mean_Differential","P_Value","Holm_Adjusted_P"]],6), "Sensitivity final_forecast_loss_tests.csv",
                    "Positive mean differential favours the candidate; statistical evidence requires the adjusted p-value.", True))
    return section("Forecasting and backtesting", "Frozen 2025 forecasting results and controlled, retrospective VIX sensitivity.", items)


def options_tab():
    items = []
    comp = read(PROCESSED / "vix_6a_final_forecast_comparison.csv",
                ["Version","Sample","Model","Observations","MAE","RMSE","Forecast_Realised_Correlation"])
    cols = ["Version","Sample","Model","Observations","Mean_Forecast_Error_PP","MAE","RMSE","Forecast_Realised_Correlation","Forecast_Above_Realised_Pct"]
    items.append(card("Reconciled implied vs realised volatility", table(comp[[c for c in cols if c in comp.columns]],4),
                      "vix_6a_final_forecast_comparison.csv",
                      "Forward 21-trading-day annualised RMS log-return volatility; non-overlapping windows shown separately.", True))
    daily = optional(PROCESSED / "implied_realised_volatility.csv",
                  ["Date","Trailing_Realised_Vol_21D","Forward_Realised_Vol_21D"])
    ref = optional(PROCESSED / "vix_source_reconciliation.csv", ["Date","Reconciled_VIX_Close"])
    if daily is not None and ref is not None:
        d = daily[["Date","Trailing_Realised_Vol_21D","Forward_Realised_Vol_21D"]].merge(
            ref[["Date","Reconciled_VIX_Close"]],on="Date",validate="one_to_one").sort_values("Date")
        items.append(card("VIX and realised SPY volatility", line(d,"Date",
            [("Reconciled_VIX_Close","VIX (Cboe)"),("Trailing_Realised_Vol_21D","Trailing realised"),
             ("Forward_Realised_Vol_21D","Forward realised")],"Annualised volatility (%)",420),
            "implied_realised_volatility.csv + vix_source_reconciliation.csv",
            "Forward realised volatility is an ex-post outcome, not information available to a forecast on the plotted date.",True))
    price_cols = ["Spot_Price","Strike_Price","Maturity_Days","Volatility_Pct","Call_Price","Put_Price"]
    scenarios, source = locate(price_cols, lambda d: len(d)==168, exclude=("audit","reconcil","scenario_path"))
    if scenarios is not None:
        atm = scenarios.loc[np.isclose(scenarios["Spot_Price"],100) &
          scenarios["Maturity_Days"].eq(30) & np.isclose(scenarios["Volatility_Pct"],20)].sort_values("Strike_Price")
        if not atm.empty and atm["Strike_Price"].is_unique:
            items.append(card("Black–Scholes price across strikes",line(atm,"Strike_Price",[("Call_Price","Call"),("Put_Price","Put")],"Theoretical price"),
                            source,"Synthetic spot 100, 30-day maturity, volatility 20%; not observed market quotes."))
    for title, fields in [
        ("Monte Carlo pricing validation", ["Method","Option_Type","Observations","Mean_Absolute_Error","RMSE","Mean_Standard_Error","CI_Coverage_Pct"]),
        ("Finite-difference PDE pricing validation", ["Method","Option_Type","Observations","Mean_Absolute_Error","Maximum_Absolute_Error","RMSE","Mean_Joint_Solver_Runtime_Seconds"]),
    ]:
        df, src = locate(fields, lambda f: len(f)==4)
        if df is not None:
            items.append(card(title,table(df[fields],6),src,"Theoretical European options; benchmarked against analytical Black–Scholes prices.",True))
        else:
            items.append(unavailable(title,"Result file not identified unambiguously; add after the source inventory is verified."))
    risk_fields = ["Report","Scenario","Expected_Return_Pct","Standard_Deviation_Pct","Probability_Of_Loss_Pct","VaR_95_Loss_Pct","Expected_Shortfall_95_Loss_Pct"]
    df, src = locate(risk_fields,lambda f: len(f)==70 and "Asset" in f.columns and f["Asset"].eq("Equal_Weight_Portfolio").any())
    if df is not None:
        portfolio = df.loc[df["Asset"].eq("Equal_Weight_Portfolio"),risk_fields]
        items.append(card("Conditional cross-asset scenario risk",table(portfolio,4),src,
            "Hypothetical event shocks; empirical 2021–24 residual support, not a forecast of scenario likelihood.",True))
    items.append(card("Market option-chain analysis",
        '<p class="missing">Live SPX implied-volatility smiles, skew and risk-neutral distributions are deferred until a usable two-sided market snapshot is available.</p>',
        detail="Historical options models and scenario prices are theoretical; do not present them as observed market trades."))
    return section("Volatility and derivatives", "Market-implied volatility, analytical pricing and numerical risk methods.",items)


def integrity_tab(run):
    baseline = read(run/"baseline_reproduction.csv",["Dataset","Passed"])
    controls = read(run/"sensitivity_control_checks.csv",["Control","Passed"])
    integrity = read(run/"original_file_integrity.csv",["File","Unchanged"])
    truth = lambda s: s.astype(str).str.lower().eq("true")
    checks = [kpi("Reproduced outputs",f"{truth(baseline['Passed']).sum()} / {len(baseline)}","Baseline numerical checks"),
              kpi("Sensitivity controls",f"{truth(controls['Passed']).sum()} / {len(controls)}","Frozen inputs and unaffected outputs"),
              kpi("Original files unchanged",f"{truth(integrity['Unchanged']).sum()} / {len(integrity)}","SHA256 comparison")]
    items = ['<div class="kpis wide">'+"".join(checks)+'</div>',
        card("Original baseline reproduction",table(baseline[["Dataset","Passed"]]),"baseline_reproduction.csv",wide=True),
        card("Sensitivity validation",table(controls[["Control","Passed"]]),"sensitivity_control_checks.csv",wide=True),
        card("Research limitations and scope", """<ul class="limitations">
<li>2020–2025 common trading calendar; 2021–2023 training, 2024 validation and frozen 2025 testing.</li>
<li>Historical VIX release-date metadata inconsistencies remain documented. Raw Cboe values support the anomalous prices, but original availability timestamps were not independently proven.</li>
<li>Reconciled common-calendar VIX is a retrospective sensitivity specification, not a new untouched test. Original results and selections are preserved.</li>
<li>Federal funds and growth/inflation features are historical data-vintage constructs; regime labels are project-defined and use nominal GDP momentum.</li>
<li>Announcement associations are not identified causal effects. Small samples, simultaneous announcements and multiple testing matter.</li>
<li>Event forecasting uses only three inflation and four labour-market test events; estimates are exploratory.</li>
<li>VIX references SPX options while realised volatility uses SPY as a proxy. Option pricing and tail-risk scenarios are hypothetical, not observed trades.</li>
<li>Cash assumes zero return; transaction-cost scenarios are simplified. Return-to-volatility ratios are not risk-free-rate-adjusted Sharpe ratios.</li>
<li>Twenty-one daily econometric and frozen evaluation outputs were reproduced; the complete acquisition-to-report pipeline has not been independently rerun.</li>
<li>Live SPX option-chain validation awaits eligible two-sided quotes.</li></ul>""",wide=True)]
    return section("Research integrity", "Reproducibility, methodological boundaries and preserved experiments.",items)


CSS = """
:root{--ink:#182a41;--muted:#566a7f;--line:#dbe3ea;--bg:#f3f6f8;--navy:#10233c;--accent:#147e80}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--ink);font:14px/1.55 'Segoe UI',Arial,sans-serif}
header{background:var(--navy);color:white;padding:34px max(24px,calc((100vw - 1380px)/2));border-bottom:3px solid #24988e}
header h1{font-size:clamp(25px,3vw,39px);letter-spacing:-.035em;line-height:1.12;margin:0 0 8px;font-weight:640}
header p{margin:0;color:#b7c9dc;font-size:15px}nav{background:white;border-bottom:1px solid var(--line);position:sticky;top:0;z-index:20;padding:0 max(16px,calc((100vw - 1380px)/2));display:flex;overflow-x:auto;gap:3px}
nav button{font:600 14px 'Segoe UI',Arial,sans-serif;background:transparent;border:0;border-bottom:3px solid transparent;color:var(--muted);padding:17px 15px;white-space:nowrap;cursor:pointer}
nav button:hover{color:var(--accent);background:#f7fafa}nav button[aria-selected=true]{color:var(--accent);border-bottom-color:var(--accent)}
nav button:focus-visible{outline:2px solid #147e80;outline-offset:-3px}
main{max-width:1420px;margin:auto;padding:24px 24px 48px}.section-intro{margin:0 0 19px}
h2{font-size:25px;margin:0 0 4px;letter-spacing:-.025em}h3{font-size:17px;margin:0 0 10px;line-height:1.32;letter-spacing:-.01em}.section-intro p{margin:0;color:var(--muted)}
.grid{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:17px;align-items:start}.wide{grid-column:1/-1}.panel{background:white;border:1px solid var(--line);border-radius:10px;padding:18px;min-width:0;box-shadow:0 2px 6px #10233c06}
.detail{color:var(--muted);font-size:13px;margin:0 0 12px}.source{font-size:11px;color:#6b7b8d;margin:13px 0 0;overflow-wrap:anywhere}
.kpis{display:grid;grid-template-columns:repeat(auto-fit,minmax(180px,1fr));gap:12px}.kpi{background:white;border:1px solid var(--line);border-top:3px solid var(--accent);padding:15px 17px;border-radius:8px;min-height:100px;display:flex;flex-direction:column}
.kpi span{color:var(--muted);font-weight:600}.kpi strong{font-size:28px;line-height:1.3;letter-spacing:-.035em;font-variant-numeric:tabular-nums;color:var(--ink)}.kpi small{color:var(--muted)}
.table-wrap{overflow-x:auto;max-height:460px;overflow-y:auto;border:1px solid #e3e9ee;border-radius:5px}table{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums;font-size:12px;text-align:right}
thead{position:sticky;top:0;z-index:1;background:#eaf0f4;color:#3d536b}th,td{padding:8px 10px;border-bottom:1px solid #e8edf1;white-space:nowrap;vertical-align:top}th{text-align:right;font-weight:600}td:first-child,th:first-child{text-align:left}tbody tr:nth-child(even){background:#f9fbfc}tbody tr:hover{background:#edf5f7}
.summary-lead{background:#f4faf9;border:1px solid #c8e4df;border-top:4px solid var(--accent);padding:20px 22px}
.summary-lead h3{font-size:19px}.summary-lead>p:not(.detail){font-size:19px;font-weight:600;line-height:1.5;max-width:1000px;margin:0 0 9px}
.finding-metric{font-size:clamp(29px,4vw,43px);font-weight:660;letter-spacing:-.045em;line-height:1.15;color:var(--accent);font-variant-numeric:tabular-nums}
.finding-signal{font-weight:650;color:#334b5f;margin:5px 0 12px}.finding-body{font-size:14px;margin:0 0 12px;color:#24394f}
.finding-caveat{font-size:12px;color:#5b6e80;border-top:1px solid #e5eaee;padding-top:10px;margin:0}
.missing{border-left:3px solid #bd9036;background:#fcf7eb;color:#71571f;padding:12px;margin:5px 0;border-radius:3px}.limitations{padding-left:22px;margin:0}.limitations li{margin:8px 0;color:#394f64}
footer{max-width:1420px;margin:auto;border-top:1px solid var(--line);padding:18px 24px;color:var(--muted);font-size:12px}
details{margin:16px 0}summary{cursor:pointer;color:var(--accent)}code{white-space:normal;overflow-wrap:anywhere}
[hidden]{display:none!important}.plotly{min-width:0}
@media(max-width:850px){.grid{grid-template-columns:minmax(0,1fr)}main{padding:18px 13px}header{padding:26px 16px}.panel{padding:13px}.kpis{grid-template-columns:repeat(2,minmax(0,1fr))}.kpi{min-width:0}.kpi strong{font-size:24px}}
@media(max-width:430px){.kpis{grid-template-columns:1fr 1fr}.kpi{padding:10px}.kpi strong{font-size:21px}nav button{font-size:12px;padding:13px 11px}}
"""


def render(sections, output, run):
    navigation = "".join(f'<button type="button" id="tab-{key}" role="tab" aria-controls="{key}" aria-selected="{str(idx==0).lower()}" data-tab="{key}">{escape(label)}</button>'
                         for idx,(key,label,_) in enumerate(sections))
    content = "".join(f'<section role="tabpanel" id="{key}" aria-labelledby="tab-{key}" {"hidden" if idx else ""}>{body}</section>'
                      for idx,(key,label,body) in enumerate(sections))
    used = "".join("<li><code>"+escape(p)+"</code></li>" for p in sorted(USED))
    notes = "".join("<li>"+escape(n)+"</li>" for n in NOTES)
    meta = (f'<details><summary>Source files ({len(USED)})</summary><ul>{used}</ul></details>'
            + (f'<details><summary>Optional source checks ({len(NOTES)})</summary><ul>{notes}</ul></details>' if NOTES else ""))
    js = """
function activate(name, focus) {
  const tabs = Array.from(document.querySelectorAll('[data-tab]'));
  if (!tabs.some(t => t.dataset.tab === name)) return;
  tabs.forEach(t => { const active=t.dataset.tab===name; t.setAttribute('aria-selected',String(active)); t.tabIndex=active?0:-1; if(active&&focus)t.focus(); });
  document.querySelectorAll('[role=tabpanel]').forEach(p => {p.hidden=p.id!==name;});
  const panel=document.getElementById(name);
  requestAnimationFrame(()=>requestAnimationFrame(()=>panel.querySelectorAll('.js-plotly-plot').forEach(g=>Plotly.Plots.resize(g))));
}
document.querySelectorAll('[data-tab]').forEach((button,i,all)=>{
  button.addEventListener('click',()=>activate(button.dataset.tab,false));
  button.addEventListener('keydown',e=>{
    let next;
    if(e.key==='ArrowRight')next=(i+1)%all.length;
    else if(e.key==='ArrowLeft')next=(i-1+all.length)%all.length;
    else if(e.key==='Home')next=0;
    else if(e.key==='End')next=all.length-1;
    else return;
    e.preventDefault(); activate(all[next].dataset.tab,true);
  });
});
activate(document.querySelector('[data-tab]').dataset.tab,false);
"""
    doc = f"""<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Event-driven macro research dashboard</title><style>{CSS}</style>
<script>{get_plotlyjs()}</script></head><body>
<header><h1>Event-driven macro research</h1><p>US cross-asset markets · 2020–2025 · Historical research and frozen forecasting evaluation</p></header>
<nav role="tablist" aria-label="Research sections">{navigation}</nav>
<main>{content}</main>
<footer><strong>Research scope:</strong> Historical and hypothetical analysis, not live trading signals. VIX sensitivity run: <code>{escape(run.name)}</code>. {meta}</footer>
<script>{js}</script></body></html>"""
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(doc, encoding="utf-8")


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sensitivity-run",default=DEFAULT_RUN,
                        help="Completed 7A.5B sensitivity run directory name")
    args=parser.parse_args()
    if not re.fullmatch(r"[A-Za-z0-9_-]+",args.sensitivity_run):
        raise SystemExit("Pass a run directory name, not a path.")
    run=RUNS/args.sensitivity_run
    # The selected run is explicit and must have passed all three saved checks.
    for name,column in [("baseline_reproduction.csv","Passed"),
                        ("sensitivity_control_checks.csv","Passed"),
                        ("original_file_integrity.csv","Unchanged")]:
        f=read(run/name,[column])
        if f.empty or not f[column].astype(str).str.lower().eq("true").all():
            raise RuntimeError(f"Selected sensitivity run did not pass {name}.")
    robust, event_source = primary_event_results()
    sections=[
        ("summary","Executive summary",executive_summary_tab(run, robust, event_source)),
        ("markets","Markets",market_tab()),
        ("regimes","Macro regimes",regime_tab()),
        ("events","Announcement studies",event_tab(robust, event_source)),
        ("forecasts","Forecasting & strategies",forecasting_tab(run)),
        ("options","Volatility & options",options_tab()),
        ("integrity","Research integrity",integrity_tab(run)),
    ]
    output=ROOT/"reports"/"dashboard"/"event_driven_macro_dashboard.html"
    render(sections,output,run)
    print("\nDashboard generated successfully.")
    print("HTML:",output)
    print("Data sources displayed:",len(USED))
    print("Research sections:",len(sections))
    print("Optional source checks:",len(NOTES))
    for note in NOTES:
        print(" -",note)
    print("Original research datasets modified: False")
    print("Open the HTML file in a browser. No local server is needed.")

if __name__=="__main__":
    main()

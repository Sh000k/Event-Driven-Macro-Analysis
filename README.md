# Event-Driven Macro Analysis

**Cross-asset market reactions, return predictability and derivatives risk**

This research project studies how unexpected economic announcements are associated with US equity, bond, commodity and currency ETF returns. It tests whether macroeconomic and financial information improves daily return forecasts and executable trading strategies, then extends the analysis to numerical option pricing, conditional portfolio risk and a market-calibrated SPXW volatility surface.

The central finding is that measurable announcement-related repricing did not translate into convincing daily forecasting improvements over simple benchmarks in the frozen 2025 evaluation. A separate options-market case study illustrates the importance of volatility skew and distributional asymmetry when estimating conditional tail risk.

## Research outputs and availability

**[Read the full research report (PDF)](docs/Event_Driven_Macro_Research_Report_Revised.pdf)**

The ten-page report (nine research pages and references) presents the four research questions, methodology, original analytical figures, empirical findings, critical limitations and proposed improvements. The repository also contains the Python research framework and instructions for running the synthetic numerical pricing exercises without the historical data.

The following additional outputs are retained in the local research environment and are not distributed in this repository:

| Local output | Description |
| --- | --- |
| `reports/dashboard/event_driven_macro_dashboard_with_options.html` | Eight-section interactive research dashboard |
| `reports/options/SPXW_Market_Options_Case_Study.html` | Quote screening, volatility calibration and risk-neutral tail-risk case study |
| `reports/options/SPXW_Market_Options_Case_Study.md` | Text-based case study and validation summary |

The original research datasets, detailed audit runs and generated dashboards are excluded from Git. The static report presents original analysis and source attribution rather than the underlying option-chain records or provider graphics. See the data sources and publication policy below.

## Research questions and findings

| Question | Result | Evidence and interpretation |
| --- | --- | --- |
| How do unexpected economic announcements affect cross-asset returns? | Partially answered | Six of 84 primary single-indicator tests survived Holm adjustment. Stronger dollar returns following upside headline CPI or hawkish policy surprises, and weaker gold following hawkish surprises, were among the more robust associations. Labour-market results were sensitive to alternative specifications; daily windows do not establish causality. |
| Does the prevailing macroeconomic regime influence announcement responses? | Inconclusive | Regime-conditioned returns varied, but none of the 24 tested baseline inflation/stress interactions survived multiple-testing adjustment. |
| Can available information improve forecasts or executable strategy returns? | No robust advantage in the tested sample | Maximum full-model adjusted R² was 0.0077; none of 12 original test forecast-loss comparisons survived Holm adjustment. Active daily strategies underperformed the equal-weight long benchmark at 10 bps. |
| How can volatility measures, numerical pricing and a market-calibrated surface quantify conditional risk? | Answered conditionally | Analytical and numerical prices reconciled; conditional macro scenarios exposed volatility sensitivity; 8,415 SPXW quote nodes were fitted inside observed bid-ask intervals. Tail estimates remain model-dependent and risk-neutral. |

### Cross-asset relationships and forecasting

Daily SPY/QQQ return correlation was 0.936. SPY/TLT correlation changed from −0.122 daily to +0.342 monthly, illustrating the importance of the measurement horizon.

The table shows the frozen 2025 backtest and retrospective VIX sensitivity experiment. Values are cumulative net returns at 10 basis points of transaction costs.

| Strategy | Original 2025 evaluation | Reconciled VIX sensitivity |
| --- | ---: | ---: |
| Equal-weight long | +13.72% | +13.72% |
| Daily return regression | −2.36% | −3.42% |
| Daily direction classification | +2.13% | +2.13% |
| Event long benchmark | +2.95% | +2.95% |
| Event combined model | +1.68% | +1.68% |

Model choices were frozen using 2024 validation data. The sensitivity run retains these choices and re-evaluates the same 2025 period; it is not a second untouched out-of-sample test. Only three inflation and four labour-market releases were available in the 2025 event test.

### Volatility, numerical pricing and scenario risk

- Across 1,466 reconciled evaluation windows, VIX exceeded subsequent realised volatility by 3.78 percentage points on average. VIX had lower RMSE but higher MAE than trailing realised volatility.
- Black–Scholes prices were used as an analytical benchmark for implied-volatility inversion, numerical Greeks, Monte Carlo pricing and finite-difference solvers.
- Antithetic variates reduced estimator variance by approximately 43–50% in the documented ATM convergence experiments.
- Crank–Nicolson achieved RMSE of approximately 0.00112 theoretical price units for calls and puts across 168 pricing scenarios per option type.
- Macro scenario simulations jointly resampled residuals from 44 inflation and 31 monetary-policy calibration events; 100,000 draws per scenario do not create additional independent historical events.

### Market-calibrated SPXW options

The SPXW case study uses a separate Cboe snapshot recorded at **15:11 UTC on 28 December 2026**. It is not part of the 2020–2025 forecasting dataset.

| Stage | Result |
| --- | --- |
| Structural and quote screening | 20,824 potential individual contracts; 18,537 eligible across 40 expirations |
| Forward calibration | 8,413 matched call-put pairs; all 40 fitted parity calibrations feasible within the observed intervals |
| Implied volatility inversion | 17,391 solved midpoint IVs; 8,415 preferred OTM nodes passed the quality screen |
| Constrained surface | All 8,415 fitted nodes inside bid-ask intervals within numerical tolerance; 43 of 43 checked calendar overlaps passed |
| Distribution extraction | 354 of 360 requested quantiles identified on observed support; no invented tails or mass renormalisation |
| Tail-risk checks | 113 of 120 VaR/ES requests identified, one bounded and six withheld due to two incompatible boundary maturities |

Selected 99% **risk-neutral** expected shortfall (ES) relative to snapshot SPX spot:

| Actual days to expiry | Fitted surface ES | Constant-ATM-volatility lognormal ES |
| ---: | ---: | ---: |
| 7 | 8.59% | 3.92% |
| 30 | 22.95% | 9.08% |
| 60 | 35.75% | 13.63% |
| 93 | 45.85% | 17.28% |
| 184 | 63.66% | 25.28% |

The fit is supported by observed quotes over tested ranges only. Individual quote timestamps were unavailable, freshness was not verified, and global no-arbitrage was not certified. The two boundary-incompatible expirations are excluded from full-distribution inference. These risk-neutral values are conditional on the fitted surface, **not** physical crash probabilities or forecasts of actual losses.

## Research design

| Component | Scope |
| --- | --- |
| Financial instruments | SPY, QQQ, TLT, GLD, USO and UUP |
| Historical market period | 2 January 2020–31 December 2025; 1,508 trading dates |
| Point-in-time features | CPI, nominal GDP, unemployment, federal funds rate, Treasury yields and VIX |
| Announcement studies | CPI, GDP, labour market and monetary policy; 268 releases in the expanded calendar |
| Event windows | Three trading days before through three days after the release; same-day overlap and reduced-overlap sensitivity controls |
| Daily forecasting split | 2021–2023 training (703 dates), 2024 validation (252), 2025 frozen test (250) per asset on the common sample |
| Conditional scenarios | 2021–2024 calibration; ten hypothetical economic shocks, with no 2025 calibration observations |
| Market options | One separate SPXW snapshot on 28 December 2026; 40 expirations |

### Methods and implementation

- **Data engineering:** historical economic vintages, point-in-time release alignment, financial return construction, data reconciliation, provenance hashes and timing audits.
- **Econometrics:** OLS with HC3/HAC inference, joint surprise regressions, Holm correction, regime interactions, leverage and sample sensitivity.
- **Machine learning:** expanding estimation, OLS/Ridge and random forest regression, logistic classification, chronological model selection, benchmark forecasts and loss-differential tests.
- **Strategy evaluation:** executable signals, gross and net exposure, turnover, transaction costs, drawdown and frozen testing.
- **Derivatives:** Black–Scholes, Brent and bisection inversion, analytical and numerical Greeks, antithetic Monte Carlo, Backward Euler and Crank–Nicolson methods.
- **Market calibration:** put-call parity, discounted-forward Black IV inversion, OTM quote filtering, constrained piecewise-quadratic call-price fitting, density extraction and tail-moment bounds.
- **Risk:** conditional empirical residual resampling, VaR, ES, option repricing, volatility-transmission sensitivity and market-implied probability bounds.

## Project structure

Selected research scripts are shown below. The static research report is included under `docs/`. The `data/` and `reports/` directories are local-only and intentionally omitted from the repository; they are shown to explain the local research workflow.

```text
Work_Project/
├── README.md
├── requirements.txt
├── .gitignore
├── main.py                           # Status and local dashboard entry point
├── legacy_data_pipeline.py           # Original data acquisition and point-in-time construction
├── run_market_analysis.py             # Market analysis and return construction
├── run_macro_analysis.py              # Macro feature construction
├── regime_performance_analysis.py      # Regime-conditional performance analysis
├── docs/
│   └── Event_Driven_Macro_Research_Report_Revised.pdf  # Research report
├── src/
│   ├── data_collection.py
│   ├── data_alignment.py
│   ├── economic_event_calendar.py
│   ├── joint_macro_surprise_models.py
│   ├── regime_dependent_event_models.py
│   ├── daily_macro_econometric_models.py
│   ├── daily_return_prediction.py
│   ├── daily_direction_prediction.py
│   ├── event_driven_return_prediction.py
│   ├── strategy_backtesting.py
│   ├── final_out_of_sample_evaluation.py
│   ├── implied_realised_volatility.py
│   ├── black_scholes_pricing.py
│   ├── implied_volatility.py
│   ├── option_greeks.py
│   ├── monte_carlo_pricing.py
│   ├── finite_difference_option_pricing.py
│   ├── macro_monte_carlo_scenarios.py
│   ├── option_portfolio_monte_carlo.py
│   ├── inspect_option_chains.py
│   ├── clean_option_chains.py
│   ├── option_economic_consistency.py
│   ├── market_implied_volatility.py
│   ├── option_volatility_surface.py
│   ├── risk_neutral_distributions.py
│   ├── market_implied_tail_risk.py
│   ├── build_research_dashboard.py
│   ├── build_options_case_study.py
│   ├── project_integrity_audit.py
│   ├── repository_readiness_audit.py
│   ├── monetary_policy_surprise_download.py
│   ├── vix_reconciled_candidate_dataset.py
│   └── vix_model_sensitivity_runner.py
├── data/
│   ├── raw/                         # Local source files
│   ├── processed/                   # Local research outputs
│   └── audit/vix_sensitivity/       # Isolated sensitivity runs
└── reports/
    ├── Event_Driven_Macro_Research_Report_Revised.pdf
    ├── dashboard/
    │   ├── event_driven_macro_dashboard.html
    │   └── event_driven_macro_dashboard_with_options.html
    └── options/
        ├── SPXW_Market_Options_Case_Study.html
        └── SPXW_Market_Options_Case_Study.md
```

## Installation and local usage

The research environment was Python **3.13.18** on Windows. Direct Python dependencies are pinned in [requirements.txt](requirements.txt). Installation, import and dependency checks were completed in a separate virtual environment; `python -m pip check` reported no broken requirements. A fresh-machine, acquisition-to-report rebuild has not been independently validated.

### Set up a fresh environment

From the repository root in PowerShell, using Python 3.13:

```powershell
python --version
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m pip check
python main.py --help
python main.py status
```

The status command checks for saved local datasets and generated outputs under `reports/`; missing-file notices are expected in a public clone. The included research report under `docs/` can be read independently. `main.py` does not download market data or re-estimate models.

### Numerical pricing exercises

The theoretical European option experiments use synthetic inputs. The analytical pricing stage writes outputs used by the implied-volatility, Greeks, Monte Carlo and finite-difference exercises. In a separate working copy, the intended sequence is:

```powershell
python src/black_scholes_pricing.py
python src/implied_volatility.py
python src/option_greeks.py
python src/monte_carlo_pricing.py
python src/finite_difference_option_pricing.py
```

The numerical exercises were validated against the analytical Black–Scholes benchmark in the original environment. The five-script sequence was independently rerun successfully from a data-free source archive in an existing Linux Python 3.12.16 environment (NumPy 2.3.5, pandas 2.2.3, SciPy 1.17.0). The synthetic validation checks passed and the reported Monte Carlo and PDE pricing RMSE values were reproduced to displayed precision. This is not a fresh installation of the exact pinned Windows environment or a full historical rebuild. Scripts that write outputs should be run in a separate working copy rather than over the preserved historical research.

### Historical research entry points

| Script | Purpose |
| --- | --- |
| [legacy_data_pipeline.py](legacy_data_pipeline.py) | Original market downloads, economic vintages, initial releases, market preparation and point-in-time alignment |
| [run_market_analysis.py](run_market_analysis.py) | Market returns, descriptive statistics, performance, volatility, drawdowns and correlations |
| [run_macro_analysis.py](run_macro_analysis.py) | Construction of macroeconomic features from prepared inputs |
| [regime_performance_analysis.py](regime_performance_analysis.py) | Conditional asset performance by macroeconomic regime |
| [src/final_out_of_sample_evaluation.py](src/final_out_of_sample_evaluation.py) | Frozen-selection 2025 forecasting and backtesting evaluation |
| [src/build_options_case_study.py](src/build_options_case_study.py) | Integration of saved market options outputs and optional dashboard generation |
| [src/repository_readiness_audit.py](src/repository_readiness_audit.py) | Read-only checks of source syntax, dependency candidates, credentials and Git staging |

Historical scripts require the corresponding authorised raw or intermediate datasets. They are not a one-command rebuild. The legacy acquisition script may request fresh data and overwrite local outputs; consult its input/output paths before running it. New data vintages, calendars and market snapshots can change results. Preserve the frozen 2025 experiment in an isolated copy.

If using the FRED/ALFRED API, obtain your own API key and provide it as the `FRED_API_KEY` environment variable before running the historical acquisition scripts. Never hard-code credentials or commit local credential files. The market-data helper is import-safe; to explicitly acquire and save the non-vintage macro series alone, run `python -m src.data_collection` from the repository root. The legacy acquisition runner explicitly performs this download before reconstructing the original pipeline.

### Read the research report and view local outputs

The [included research report](docs/Event_Driven_Macro_Research_Report_Revised.pdf) can be read directly from the repository or opened locally in PowerShell:

```powershell
Invoke-Item .\docs\Event_Driven_Macro_Research_Report_Revised.pdf
```

For users with the original authorised research outputs available locally, the status command and dashboard can be used without rerunning models:

```powershell
python main.py status
Invoke-Item .\reports\dashboard\event_driven_macro_dashboard_with_options.html
```

The dashboard command requires the local HTML file; it is not included in the public repository.

### Refresh the local presentation from saved datasets

With the historical research outputs, VIX sensitivity run and all 6C options outputs present, the integration script reads and validates the 14 source tables and builds the enhanced dashboard and options case study. It does not refit models or download new data.

```powershell
python src/build_options_case_study.py --dashboard --sensitivity-run 20261226T215350Z_c516ff8e
Invoke-Item .\reports\dashboard\event_driven_macro_dashboard_with_options.html
```

This regenerates the presentation files, leaving the original dashboard and research datasets unchanged. Replace the sensitivity-run identifier only if intentionally using another validated isolated run. Plotly is required for the dashboard; the standalone options case study can be rebuilt without the `--dashboard` flag.

### Research lineage

| Research stage | Representative saved evidence |
| --- | --- |
| Point-in-time data and features | `point_in_time_data.csv`, `market_returns.csv`, `macro_features.csv`, `daily_prediction_dataset.csv` |
| Frozen evaluation | `regression_test_comparison.csv`, `classification_test_comparison.csv`, `final_forecast_loss_tests.csv`, `backtest_test_summary.csv` |
| VIX sensitivity | `data/audit/vix_sensitivity/runs/20261226T215350Z_c516ff8e/` |
| SPXW source and calibration | `option_chain_metadata.csv`, `option_chain_validation.csv`, `option_economic_consistency_validation.csv` |
| Market options risk | `option_market_iv_validation.csv`, `option_surface_validation.csv`, `option_risk_neutral_validation.csv`, `option_tail_risk_validation.csv` |

The archived VIX sensitivity run reproduced 21 original model outputs, passed 14 controls and verified that no original project files changed among 283 checked. It corrected a feature candidate under an alternative VIX calendar convention without reselecting models. The 6C integration preserved original research data and the original dashboard.

The local dashboard and presentation workflows are not an end-to-end acquisition, training and validation pipeline. Re-running data acquisition can change source vintages, historical inputs and frozen research results.

## Limitations and future research

- **Event identification:** daily returns can incorporate other news; timestamped intraday prices and joint-release analysis could improve attribution.
- **Inference:** short event histories, limited regime episodes and serial dependence restrict statistical power; additional independent events and block or episode-level resampling could help.
- **Forecast evaluation:** further testing should use genuinely unseen periods, pre-specified model selection and independent benchmarks.
- **Execution:** simplified costs, ETF proxies and zero interest on cash restrict backtest realism; observed spreads, slippage, financing and matched exposures would improve it.
- **Risk modelling:** linear responses and finite residual support limit macro stress scenarios. Market options fitting and tail inference require repeated snapshots, independent rate/forward references and alternative shape constraints.

## Data sources, citation and availability

The original study used the following sources. URLs identify the providers and documentation; they do not guarantee access to the exact historical vintage or grant permission to redistribute the data.

| Data | Source and access route |
| --- | --- |
| Historical ETF prices | [Yahoo Finance](https://finance.yahoo.com/), accessed through the `yfinance` Python package |
| Economic observations and historical vintages | Federal Reserve Bank of St. Louis: [FRED](https://fred.stlouisfed.org/) and [ALFRED](https://alfred.stlouisfed.org/). Original series include CPIAUCSL, GDP, GNPCA, FEDFUNDS, DGS10, UNRATE and VIXCLS. |
| Economic announcement expectations | [Forex Factory economic calendar](https://www.forexfactory.com/calendar), using the original local cache for the historical experiment. The acquisition script references the [Forex Factory Calendar dataset hosted on Hugging Face](https://huggingface.co/datasets/Ehsanrs2/Forex_Factory_Calendar); this is the actual cache access route, not a claim of redistribution permission. Verify the applicable terms before acquiring or using the cache. |
| Monetary-policy surprises | Federal Reserve Bank of San Francisco, [U.S. Monetary Policy Event-Study Database (USMPD)](https://www.frbsf.org/research-and-insights/data-and-indicators/us-monetary-policy-event-study-database/); [monetary-policy-surprises.zip](https://www.frbsf.org/wp-content/uploads/monetary-policy-surprises.zip), retrieved through `src/monetary_policy_surprise_download.py`. The archived ZIP includes `mps.csv`, `mps_minutes.csv` and `y1.csv`, with archive entry timestamps dated 10 December 2026, as well as R code and a publisher README. |
| Historical VIX reference | [Cboe VIX historical data](https://www.cboe.com/tradable_products/vix/vix_historical_data) |
| SPXW options-chain snapshot | [Cboe SPX quotes dashboard](https://www.cboe.com/data/quotes/SPX/options), manual CSV export recorded on 28 December 2026 |

**Monetary-policy data citation:** Acosta, M., Ajello, A., Bauer, M., Loria, F., and Miranda-Agrippino, S. (2026). Financial Market Effects of FOMC Communication: Evidence from a New Event-Study Database. *Federal Reserve Bank of San Francisco Working Paper 2025-30*, revised August 2026. [https://doi.org/10.24148/wp2025-30](https://doi.org/10.24148/wp2025-30).

### Data access and publication policy

- Third-party raw and processed datasets, historical snapshots, local audit files and generated HTML reports are not included. The static research report and README contain original analytical findings and source attribution.
- Users seeking to reproduce historical analyses must acquire their own authorised data and observe the applicable provider and series-specific terms.
- Review the [FRED terms of use](https://fred.stlouisfed.org/legal/terms/), [Yahoo terms of service](https://legal.yahoo.com/ie/en/yahoo/terms/otos/index.html), [Forex Factory notices](https://www.forexfactory.com/notices), [San Francisco Fed site policies](https://www.frbsf.org/site-policies/) and [Cboe website terms](https://www.cboe.com/terms/). Where necessary, seek written permission for redistribution or public use of derived material; Cboe provides a [content permissions process](https://www.cboe.com/use-of-content/).
- The report and README present research summaries and do not include the underlying dataset records. Data sources and market observations remain subject to applicable provider terms and rights; citation does not establish permission. No blanket permission for reuse of the report's data-derived results or additional derived outputs is asserted.
- Credentials, personal configuration, virtual environments, local data and unapproved derived outputs must remain excluded. No open-source licence is supplied with this repository.

A fresh-machine acquisition-to-report rebuild and independent reconciliation of all report figures against saved CSVs remain outstanding. This is historical and model-based research, not live trading performance or investment advice.

from pathlib import Path
from importlib.metadata import version, PackageNotFoundError
import hashlib
import ast
import platform
import tokenize

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
PROCESSED = ROOT / "data" / "processed"
SRC = ROOT / "src"

ASSETS = ["SPY", "QQQ", "TLT", "GLD", "USO", "UUP"]

MACRO_SERIES = [
    "CPI", "GDP", "GNP", "FEDFUNDS",
    "DGS10", "UNRATE", "VIX"
]

AUDIT_OUTPUTS = {
    "project_integrity_checks.csv",
    "project_file_manifest.csv",
    "project_environment_versions.csv",
    "project_audit_summary.csv",
}

checks = []
manifest = []


# ============================================================
# 1. Audit helper functions
# ============================================================

def record(section, name, status, details=""):

    checks.append({
        "Section": section,
        "Check": name,
        "Status": status,
        "Details": str(details),
    })


def check(section, name, passed, details=""):

    record(
        section,
        name,
        "PASS" if passed else "FAIL",
        details,
    )


def review(section, name, details=""):

    record(section, name, "REVIEW", details)


def close_match(a, b, atol=1e-7):

    return np.allclose(
        a, b,
        atol=atol,
        rtol=0,
        equal_nan=True,
    )


def calculate_hash(path):

    digest = hashlib.sha256()

    with path.open("rb") as file:

        while chunk := file.read(1024 * 1024):
            digest.update(chunk)

    return digest.hexdigest()


def load(filename, **kwargs):

    return pd.read_csv(
        PROCESSED / filename,
        **kwargs,
    )


def run_section(name, function):

    print(f"\nAuditing {name}...")

    try:
        function()

    except Exception as error:

        record(
            name,
            "Audit execution",
            "FAIL",
            f"{type(error).__name__}: {error}",
        )


# ============================================================
# 2. File inventory and syntax checks
# ============================================================

print("Building project file manifest...")

for folder in [RAW, PROCESSED, SRC]:

    for file in sorted(folder.rglob("*")):

        if not file.is_file():
            continue

        if "__pycache__" in file.parts:
            continue

        if file.name in AUDIT_OUTPUTS:
            continue

        if file.suffix.lower() not in {
            ".csv", ".py", ".json", ".zip", ".parquet"
        }:
            continue

        entry = {
            "Relative_Path": file.relative_to(ROOT).as_posix(),
            "Filename": file.name,
            "File_Size_Bytes": file.stat().st_size,
            "SHA256": calculate_hash(file),
            "Rows": np.nan,
            "Columns": np.nan,
            "Column_Names": "",
        }

        if (
            file.suffix.lower() == ".csv"
            and PROCESSED in file.parents
        ):

            try:

                data = pd.read_csv(
                    file,
                    low_memory=False,
                )

                entry["Rows"] = len(data)
                entry["Columns"] = len(data.columns)
                entry["Column_Names"] = "|".join(data.columns)

            except Exception as error:

                review(
                    "File Manifest",
                    file.name,
                    error,
                )

        if file.suffix.lower() == ".py":

            try:

                with tokenize.open(file) as handle:
                    ast.parse(handle.read())

                check("Python Syntax", file.name, True)

            except Exception as error:

                check(
                    "Python Syntax",
                    file.name,
                    False,
                    error,
                )

        manifest.append(entry)


manifest = pd.DataFrame(manifest)


# ============================================================
# 3. Market data integrity
# ============================================================

def audit_market_data():

    market = load(
        "market_returns.csv",
        parse_dates=["Date"],
    )

    pit = load(
        "point_in_time_data.csv",
        parse_dates=["Date"],
    )

    macro = load(
        "macro_features.csv",
        parse_dates=["Date"],
    )

    regimes = load(
        "macro_regimes.csv",
        parse_dates=["Date"],
    )

    for name, data in [
        ("Market Returns", market),
        ("Point-in-Time Data", pit),
        ("Macro Features", macro),
        ("Macro Regimes", regimes),
    ]:

        check(
            "Market Data",
            f"{name}: observations",
            len(data) == 1508,
            len(data),
        )

        check(
            "Market Data",
            f"{name}: unique dates",
            not data["Date"].duplicated().any(),
        )

        check(
            "Market Data",
            f"{name}: chronological order",
            data["Date"].is_monotonic_increasing,
        )

        check(
            "Market Data",
            f"{name}: common trading dates",
            np.array_equal(
                data["Date"].to_numpy(),
                market["Date"].to_numpy(),
            ),
        )


# ============================================================
# 4. Point-in-time information integrity
# ============================================================

def audit_point_in_time():

    pit = load(
        "point_in_time_data.csv",
        parse_dates=["Date"],
    )

    for series in MACRO_SERIES:

        observation = pd.to_datetime(
            pit[f"{series}_Observation_Date"],
            errors="coerce",
        )

        release = pd.to_datetime(
            pit[f"{series}_Release_Date"],
            errors="coerce",
        )

        future_releases = (
            release > pit["Date"]
        ).sum()

        invalid_observations = (
            observation > release
        ).sum()

        same_day = (
            release == pit["Date"]
        ).sum()

        values_available = (
            pit[f"{series}_Initial_Value"].notna()
        )

        missing_metadata = (
            values_available & release.isna()
        ).sum()

        check(
            "Point-in-Time",
            f"{series}: no future releases",
            future_releases == 0,
            future_releases,
        )

        check(
            "Point-in-Time",
            f"{series}: observation before release",
            invalid_observations == 0,
            invalid_observations,
        )

        check(
            "Point-in-Time",
            f"{series}: release metadata available",
            missing_metadata == 0,
            missing_metadata,
        )

        expected_age = (
            pit["Date"] - release
        ).dt.days

        stored_age = pd.to_numeric(
            pit[f"{series}_Data_Age"],
            errors="coerce",
        )

        check(
            "Point-in-Time",
            f"{series}: data age reconciliation",
            close_match(expected_age, stored_age),
        )

        if same_day:

            review(
                "Point-in-Time",
                f"{series}: same-day availability",
                f"{same_day} dates require release-time review",
            )


# ============================================================
# 5. Financial return reconciliation
# ============================================================

def audit_returns():

    market = load(
        "market_returns.csv",
        parse_dates=["Date"],
    ).set_index("Date")

    prices = load(
        "point_in_time_data.csv",
        parse_dates=["Date"],
    ).set_index("Date")

    prices = prices.reindex(market.index)

    for asset in ASSETS:

        price = prices[asset]

        expected_daily = (
            price.pct_change(fill_method=None) * 100
        )

        expected_cumulative = (
            price / price.iloc[0] - 1
        ) * 100

        check(
            "Financial Returns",
            f"{asset}: valid prices",
            np.isfinite(price).all() and (price > 0).all(),
        )

        check(
            "Financial Returns",
            f"{asset}: daily return reconciliation",
            close_match(
                expected_daily,
                market[f"{asset}_Daily_Return"],
            ),
        )

        check(
            "Financial Returns",
            f"{asset}: cumulative return reconciliation",
            close_match(
                expected_cumulative,
                market[f"{asset}_Cumulative_Return"],
            ),
        )


# ============================================================
# 6. Macro feature and regime consistency
# ============================================================

def audit_macro_features():

    macro = load("macro_features.csv")
    regimes = load("macro_regimes.csv")

    for column in macro.columns:

        if column == "Date":
            continue

        check(
            "Macro Features",
            f"{column}: regime dataset consistency",
            close_match(
                macro[column],
                regimes[column],
            ),
        )

    missing_momentum = regimes[
        [
            "GDP_Momentum_PP",
            "Inflation_Momentum_PP",
        ]
    ].isna().any(axis=1)

    insufficient = (
        regimes["Macro_Regime"] == "Insufficient Data"
    )

    check(
        "Macro Regimes",
        "Insufficient-data classification consistency",
        np.array_equal(missing_momentum, insufficient),
    )

    check(
        "Macro Regimes",
        "No missing regime labels",
        regimes["Macro_Regime"].notna().all(),
    )


# ============================================================
# 7. Economic announcement calendar
# ============================================================

def audit_economic_calendar():

    calendar = load(
        "economic_event_calendar.csv",
        parse_dates=[
            "Release_Date",
            "Candidate_Event_Trading_Date",
            "First_Visible_Trading_Date",
        ],
    )

    market = load(
        "market_returns.csv",
        parse_dates=["Date"],
    )

    check(
        "Economic Calendar",
        "166 original announcements",
        len(calendar) == 166,
        len(calendar),
    )

    check(
        "Economic Calendar",
        "Trading dates not before releases",
        (
            calendar["Candidate_Event_Trading_Date"]
            >= calendar["Release_Date"]
        ).all(),
    )

    check(
        "Economic Calendar",
        "Visibility dates not before releases",
        (
            calendar["First_Visible_Trading_Date"]
            >= calendar["Release_Date"]
        ).all(),
    )

    check(
        "Economic Calendar",
        "Candidate dates are market trading dates",
        calendar["Candidate_Event_Trading_Date"]
        .isin(market["Date"]).all(),
    )

    cpi = load(
        "cpi_surprises_validated.csv",
        parse_dates=["Release_Date"],
    )

    available = cpi[
        [
            "Headline_Surprise_PP",
            "Core_Surprise_PP",
        ]
    ].notna().all(axis=1)

    check(
        "Economic Calendar",
        "63 complete CPI surprise observations",
        available.sum() == 63,
        available.sum(),
    )

    check(
        "Economic Calendar",
        "Unique CPI release dates",
        not cpi["Release_Date"].duplicated().any(),
    )


# ============================================================
# 8. Predictive dataset chronology
# ============================================================

def audit_predictive_data():

    candidates = manifest.loc[
        manifest["Rows"].eq(7230)
    ]

    found = False

    for row in candidates.itertuples():

        dataset = pd.read_csv(
            ROOT / row.Relative_Path
        )

        if not {
            "Asset", "Sample"
        }.issubset(dataset.columns):
            continue

        date_column = next(
            (
                column for column in [
                    "Target_Date",
                    "Date",
                    "Forecast_Date",
                    "Return_Date",
                ]
                if column in dataset.columns
            ),
            None,
        )

        if date_column is None:
            continue

        found = True

        dates = pd.to_datetime(
            dataset[date_column]
        )

        correct_split = (
            (
                dataset["Sample"].eq("Training")
                & dates.dt.year.between(2021, 2023)
            )
            |
            (
                dataset["Sample"].eq("Validation")
                & dates.dt.year.eq(2024)
            )
            |
            (
                dataset["Sample"].eq("Testing")
                & dates.dt.year.eq(2025)
            )
        )

        check(
            "Predictive Modelling",
            f"{row.Filename}: chronological split",
            correct_split.all(),
        )

        check(
            "Predictive Modelling",
            f"{row.Filename}: unique asset-date keys",
            not dataset.duplicated(
                ["Asset", date_column]
            ).any(),
        )

        for asset in ASSETS:

            for sample, expected_count in [
                ("Training", 703),
                ("Validation", 252),
                ("Testing", 250),
            ]:

                count = (
                    dataset["Asset"].eq(asset)
                    & dataset["Sample"].eq(sample)
                ).sum()

                check(
                    "Predictive Modelling",
                    f"{asset}: {sample} observations",
                    count == expected_count,
                    count,
                )

        if "Feature_Date" in dataset.columns:

            feature_dates = pd.to_datetime(
                dataset["Feature_Date"]
            )

            check(
                "Predictive Modelling",
                f"{row.Filename}: feature timing",
                (feature_dates < dates).all(),
            )

        else:

            review(
                "Predictive Modelling",
                f"{row.Filename}: feature date",
                "Explicit Feature_Date column not found.",
            )

    if not found:

        review(
            "Predictive Modelling",
            "Predictive panel identification",
            "Identify original predictive dataset manually.",
        )


# ============================================================
# 9. Frozen backtest integrity
# ============================================================

def audit_backtesting():

    candidates = manifest.loc[
        manifest["Rows"].eq(9000)
    ]

    found = False

    for row in candidates.itertuples():

        dataset = pd.read_csv(
            ROOT / row.Relative_Path
        )

        if not {
            "Strategy", "Cost_BPS"
        }.issubset(dataset.columns):
            continue

        found = True

        check(
            "Frozen Backtest",
            "Nine strategies",
            dataset["Strategy"].nunique() == 9,
        )

        check(
            "Frozen Backtest",
            "Four transaction cost scenarios",
            set(dataset["Cost_BPS"]) == {
                0, 5, 10, 25
            },
        )

        counts = dataset.groupby([
            "Strategy", "Cost_BPS"
        ]).size()

        check(
            "Frozen Backtest",
            "250 observations per strategy-cost group",
            len(counts) == 36 and counts.eq(250).all(),
        )

        date_column = next(
            (
                column for column in [
                    "Date",
                    "Trading_Date",
                    "Execution_Date",
                    "Return_Date",
                ]
                if column in dataset.columns
            ),
            None,
        )

        if date_column:

            dates = pd.to_datetime(
                dataset[date_column]
            )

            check(
                "Frozen Backtest",
                "2025 test period only",
                dates.dt.year.eq(2025).all(),
            )

            check(
                "Frozen Backtest",
                "Unique strategy-cost-date keys",
                not dataset.duplicated([
                    "Strategy",
                    "Cost_BPS",
                    date_column,
                ]).any(),
            )

        else:

            review(
                "Frozen Backtest",
                "Trading date identification",
                row.Filename,
            )

    if not found:

        review(
            "Frozen Backtest",
            "2025 backtest dataset identification",
            "Identify original test dataset manually.",
        )


# ============================================================
# 10. Monte Carlo calibration
# ============================================================

def audit_calibration():

    calibration = load(
        "macro_scenario_residuals.csv",
        parse_dates=["Release_Date"],
    )

    counts = calibration[
        "Report"
    ].value_counts().to_dict()

    check(
        "Monte Carlo",
        "44 inflation and 31 monetary policy events",
        counts == {
            "Inflation": 44,
            "Monetary Policy": 31,
        },
        counts,
    )

    check(
        "Monte Carlo",
        "Calibration restricted to 2021-2024",
        calibration["Release_Date"]
        .dt.year.between(2021, 2024).all(),
    )

    vix = load(
        "macro_vix_calibration_refresh_audit.csv"
    )

    unchanged = (
        vix["VIX_Input_Unchanged"]
        .astype(str)
        .str.lower()
        .eq("true")
    )

    check(
        "Monte Carlo",
        "75 unchanged VIX calibration inputs",
        len(vix) == 75 and unchanged.all(),
        unchanged.sum(),
    )


# ============================================================
# 11. Derivatives validation
# ============================================================

def audit_derivatives():

    options = load(
        "black_scholes_prices.csv"
    )

    T = options["Maturity_Days"] / 365

    parity_error = (
        options["Call_Price"]
        - options["Put_Price"]
        - (
            options["Spot_Price"]
            * np.exp(-0.015 * T)
            - options["Strike_Price"]
            * np.exp(-0.04 * T)
        )
    ).abs()

    check(
        "Analytical Pricing",
        "168 option scenarios",
        len(options) == 168,
    )

    check(
        "Analytical Pricing",
        "Put-call parity",
        parity_error.max() < 1e-8,
        parity_error.max(),
    )

    option_prices = options[
        ["Call_Price", "Put_Price"]
    ].to_numpy()

    check(
        "Analytical Pricing",
        "Finite nonnegative prices",
        (
            np.isfinite(option_prices).all()
            and (option_prices >= 0).all()
        ),
    )

    pde = load("pde_option_prices.csv")

    check(
        "Numerical PDE",
        "672 numerical prices",
        len(pde) == 672,
    )

    check(
        "Numerical PDE",
        "Maximum pricing error below 0.02",
        pde["Absolute_Error"].max() <= 0.02,
        pde["Absolute_Error"].max(),
    )

    risk = load(
        "option_scenario_risk_summary.csv"
    )

    check(
        "Option Portfolio Risk",
        "120 risk assessments",
        len(risk) == 120,
    )

    check(
        "Option Portfolio Risk",
        "Expected shortfall not below VaR",
        (
            risk["Expected_Shortfall_95_Loss"]
            >= risk["VaR_95_Loss"] - 1e-10
        ).all(),
    )


# ============================================================
# 12. Volatility reconciliation
# ============================================================

def audit_volatility():

    daily = load(
        "vix_6a_final_daily_reconciliation.csv"
    )

    check(
        "Volatility",
        "1508 complete reconciled VIX observations",
        (
            len(daily) == 1508
            and daily["Reconciled_VIX_Close"].notna().all()
        ),
    )

    validation = load(
        "vix_6a_baseline_validation.csv"
    )

    passed = (
        validation["Passed"]
        .astype(str)
        .str.lower()
        .eq("true")
    )

    check(
        "Volatility",
        "Four original 6A benchmarks reproduced",
        len(validation) == 4 and passed.all(),
    )


# ============================================================
# 13. Execute audit sections
# ============================================================

audit_sections = [
    ("Market Data", audit_market_data),
    ("Point-in-Time", audit_point_in_time),
    ("Financial Returns", audit_returns),
    ("Macro Features", audit_macro_features),
    ("Economic Calendar", audit_economic_calendar),
    ("Predictive Modelling", audit_predictive_data),
    ("Frozen Backtest", audit_backtesting),
    ("Monte Carlo", audit_calibration),
    ("Derivatives", audit_derivatives),
    ("Volatility", audit_volatility),
]

for name, function in audit_sections:

    run_section(name, function)


record(
    "Market Options Data",
    "Live SPX options chain validation",
    "DEFERRED",
    "Awaiting a usable market snapshot.",
)

review(
    "Reproducibility",
    "Full pipeline execution",
    "Saved outputs and syntax checked. "
    "Complete model pipeline not rerun.",
)

review(
    "Frozen Backtest",
    "Model selection provenance",
    "Original validation selection and frozen test "
    "results must remain preserved.",
)


# ============================================================
# 14. Environment versions
# ============================================================

environment_records = [{
    "Package": "Python",
    "Version": platform.python_version(),
}]

for package in [
    "pandas",
    "numpy",
    "scipy",
    "statsmodels",
    "scikit-learn",
    "requests",
    "yfinance",
    "plotly",
    "dash",
    "matplotlib",
    "seaborn",
]:

    try:
        installed_version = version(package)

    except PackageNotFoundError:
        installed_version = "Not installed"

    environment_records.append({
        "Package": package,
        "Version": installed_version,
    })


environment = pd.DataFrame(
    environment_records
)


# ============================================================
# 15. Final audit results
# ============================================================

audit = pd.DataFrame(checks)

summary = (
    audit.groupby(
        ["Section", "Status"]
    )
    .size()
    .unstack(fill_value=0)
    .reset_index()
)

print("\nProject File Inventory:")
print(f"Files recorded: {len(manifest)}")

print("\nIntegrity Audit Results:")
print(audit["Status"].value_counts())

print("\nAudit Results by Section:")
print(summary.to_string(index=False))

print("\nFailed Checks:")
print(
    audit.loc[
        audit["Status"].eq("FAIL")
    ].to_string(index=False)
)

print("\nChecks Requiring Review:")
print(
    audit.loc[
        audit["Status"].eq("REVIEW")
    ].to_string(index=False)
)

print("\nDeferred Checks:")
print(
    audit.loc[
        audit["Status"].eq("DEFERRED")
    ].to_string(index=False)
)

print("\nPython Environment:")
print(environment.to_string(index=False))


# ============================================================
# 16. Save audit outputs
# ============================================================

outputs = {
    "project_integrity_checks.csv": audit,
    "project_file_manifest.csv": manifest,
    "project_environment_versions.csv": environment,
    "project_audit_summary.csv": summary,
}

for filename, dataset in outputs.items():

    dataset.to_csv(
        PROCESSED / filename,
        index=False,
    )

print(f"\nAudit Datasets Saved: {len(outputs)}")

if audit["Status"].eq("FAIL").any():

    print(
        "\nProject audit identified checks "
        "requiring correction."
    )

else:

    print(
        "\nProject structural integrity checks passed. "
        "Review and deferred items remain documented."
    )
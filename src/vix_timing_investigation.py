from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
PROCESSED = ROOT / "data" / "processed"


# ============================================================
# 1. Load point-in-time VIX observations
# ============================================================

pit = pd.read_csv(
    PROCESSED / "point_in_time_data.csv"
)

columns = [
    "Date",
    "VIX_Observation_Date",
    "VIX_Release_Date",
    "VIX_Initial_Value",
    "VIX_Data_Age",
]

vix = pit[columns].copy()

for column in [
    "Date",
    "VIX_Observation_Date",
    "VIX_Release_Date",
]:

    vix[column] = pd.to_datetime(
        vix[column],
        errors="coerce",
    )


# ============================================================
# 2. Investigate timing violations
# ============================================================

vix["Observation_Release_Gap_Days"] = (
    vix["VIX_Observation_Date"]
    - vix["VIX_Release_Date"]
).dt.days

vix["Observation_Age_Days"] = (
    vix["Date"]
    - vix["VIX_Observation_Date"]
).dt.days

vix["Observation_After_Release"] = (
    vix["VIX_Observation_Date"]
    > vix["VIX_Release_Date"]
)

vix["Observation_After_Market_Date"] = (
    vix["VIX_Observation_Date"]
    > vix["Date"]
)

vix["Observation_On_Market_Date"] = (
    vix["VIX_Observation_Date"]
    == vix["Date"]
)

vix["Release_After_Market_Date"] = (
    vix["VIX_Release_Date"]
    > vix["Date"]
)

vix["Release_On_Market_Date"] = (
    vix["VIX_Release_Date"]
    == vix["Date"]
)


# ============================================================
# 3. Compare against verified Cboe observations
# ============================================================

reference = pd.read_csv(
    PROCESSED / "vix_source_reconciliation.csv",
    parse_dates=["Date"],
)

reference_lookup = reference.set_index(
    "Date"
)["Reconciled_VIX_Close"]

vix["Observation_Date_Reference_Close"] = (
    vix["VIX_Observation_Date"]
    .map(reference_lookup)
)

vix["Release_Date_Reference_Close"] = (
    vix["VIX_Release_Date"]
    .map(reference_lookup)
)

vix["Matches_Observation_Date_Close"] = np.isclose(
    vix["VIX_Initial_Value"],
    vix["Observation_Date_Reference_Close"],
    atol=1e-6,
    rtol=0,
)

vix["Matches_Release_Date_Close"] = np.isclose(
    vix["VIX_Initial_Value"],
    vix["Release_Date_Reference_Close"],
    atol=1e-6,
    rtol=0,
)

violations = vix.loc[
    vix["Observation_After_Release"]
].copy()


# ============================================================
# 4. Display timing diagnostics
# ============================================================

print("VIX Timing Summary:")

for column in [
    "Observation_After_Release",
    "Observation_After_Market_Date",
    "Observation_On_Market_Date",
    "Release_After_Market_Date",
    "Release_On_Market_Date",
]:

    print(f"{column}: {vix[column].sum()}")

print("\nObservation-Release Timing Violations:")

print(
    violations[
        [
            "Date",
            "VIX_Observation_Date",
            "VIX_Release_Date",
            "VIX_Initial_Value",
            "Observation_Release_Gap_Days",
            "Observation_Age_Days",
        ]
    ].to_string(index=False)
)

print("\nDistinct Affected Observation Dates:")

print(
    violations["VIX_Observation_Date"].nunique()
)

print("\nAffected Observation-Release Gaps:")

print(
    violations["Observation_Release_Gap_Days"]
    .value_counts()
    .sort_index()
)

print("\nReference Price Comparison:")

print(
    violations[
        [
            "Date",
            "VIX_Initial_Value",
            "Observation_Date_Reference_Close",
            "Release_Date_Reference_Close",
            "Matches_Observation_Date_Close",
            "Matches_Release_Date_Close",
        ]
    ].to_string(index=False)
)


# ============================================================
# 5. Check predictive dataset date columns
# ============================================================

predictive = pd.read_csv(
    PROCESSED / "daily_prediction_dataset.csv"
)

print("\nPredictive Dataset Columns:")

print(predictive.columns.tolist())

date_columns = [
    column
    for column in predictive.columns
    if "date" in column.lower()
    or "as_of" in column.lower()
    or "cutoff" in column.lower()
]

print("\nAvailable Predictive Timing Columns:")

print(date_columns)

if date_columns:

    selected_columns = [
        column for column in ["Asset", "Sample"]
        if column in predictive.columns
    ] + date_columns

    print("\nPredictive Timing Examples:")

    print(
        predictive[selected_columns]
        .head(10)
        .to_string(index=False)
    )


# ============================================================
# 6. Identify relevant source files
# ============================================================

manifest = pd.read_csv(
    PROCESSED / "project_file_manifest.csv"
)

relevant = manifest.loc[
    manifest["Filename"].str.contains(
        "vix|vintage|initial_release|point_in_time",
        case=False,
        regex=True,
        na=False,
    )
]

print("\nRelevant Source and Processing Files:")

print(
    relevant["Relative_Path"].to_string(index=False)
)


# ============================================================
# 7. Save diagnostic outputs
# ============================================================

vix.to_csv(
    PROCESSED / "vix_timing_full_audit.csv",
    index=False,
)

violations.to_csv(
    PROCESSED / "vix_timing_violations.csv",
    index=False,
)

print("\nVIX timing investigation completed.")


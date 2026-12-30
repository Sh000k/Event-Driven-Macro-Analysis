from pathlib import Path

import numpy as np
import pandas as pd


# ============================================================
# 1. Configuration
# ============================================================

ROOT = Path(__file__).resolve().parents[1]
PROCESSED = ROOT / "data" / "processed"

TOLERANCE = 1e-6


# ============================================================
# 2. Load datasets
# ============================================================

pit = pd.read_csv(
    PROCESSED / "point_in_time_data.csv",
    parse_dates=[
        "Date",
        "VIX_Observation_Date",
        "VIX_Release_Date"
    ]
)

reference = pd.read_csv(
    PROCESSED / "vix_source_reconciliation.csv",
    parse_dates=["Date"]
)

macro = pd.read_csv(
    PROCESSED / "macro_features.csv",
    parse_dates=["Date"]
)

prediction = pd.read_csv(
    PROCESSED / "daily_prediction_dataset.csv",
    parse_dates=[
        "Date",
        "Feature_As_Of_Date"
    ]
)

pit = pit.sort_values("Date").reset_index(drop=True)

reference = reference.sort_values(
    "Date"
).reset_index(drop=True)

macro = macro.sort_values(
    "Date"
).reset_index(drop=True)


def values_match(a, b):

    return np.isclose(
        a,
        b,
        atol=TOLERANCE,
        rtol=0,
        equal_nan=False
    )


# ============================================================
# 3. Reference trading-day alignment
# ============================================================

reference = reference[
    ["Date", "Reconciled_VIX_Close"]
].copy()

assert not reference["Date"].duplicated().any()

reference["Previous_Trading_Date"] = (
    reference["Date"].shift(1)
)

reference["Previous_Trading_Close"] = (
    reference["Reconciled_VIX_Close"].shift(1)
)

reference["Two_Days_Prior_Close"] = (
    reference["Reconciled_VIX_Close"].shift(2)
)

reference["Next_Trading_Close"] = (
    reference["Reconciled_VIX_Close"].shift(-1)
)

reference["Two_Days_Ahead_Close"] = (
    reference["Reconciled_VIX_Close"].shift(-2)
)


# ============================================================
# 4. Audit original point-in-time VIX values
# ============================================================

audit = pit[
    [
        "Date",
        "VIX_Observation_Date",
        "VIX_Release_Date",
        "VIX_Initial_Value"
    ]
].merge(
    reference,
    on="Date",
    how="left",
    validate="one_to_one"
)

audit["Observation_Release_Violation"] = (
    audit["VIX_Observation_Date"]
    > audit["VIX_Release_Date"]
)

audit["Matches_Previous_Close"] = values_match(
    audit["VIX_Initial_Value"],
    audit["Previous_Trading_Close"]
)

audit["Matches_Two_Days_Prior_Close"] = values_match(
    audit["VIX_Initial_Value"],
    audit["Two_Days_Prior_Close"]
)

audit["Matches_Same_Day_Close"] = values_match(
    audit["VIX_Initial_Value"],
    audit["Reconciled_VIX_Close"]
)

audit["Matches_Next_Day_Close"] = values_match(
    audit["VIX_Initial_Value"],
    audit["Next_Trading_Close"]
)

audit["Matches_Two_Days_Ahead_Close"] = values_match(
    audit["VIX_Initial_Value"],
    audit["Two_Days_Ahead_Close"]
)

audit["Previous_Close_Difference"] = (
    audit["VIX_Initial_Value"]
    - audit["Previous_Trading_Close"]
)

affected = audit[
    audit["Observation_Release_Violation"]
].copy()

match_columns = [
    "Matches_Previous_Close",
    "Matches_Two_Days_Prior_Close",
    "Matches_Same_Day_Close",
    "Matches_Next_Day_Close",
    "Matches_Two_Days_Ahead_Close"
]

print("\nFull VIX Price Alignment:")
print(audit[match_columns].sum())

print("\nAffected VIX Price Alignment:")
print(affected[match_columns].sum())

print("\nAffected Observation Price Comparisons:")
print(
    affected[
        [
            "Date",
            "VIX_Initial_Value",
            "Previous_Trading_Close",
            "Reconciled_VIX_Close",
            "Next_Trading_Close"
        ]
    ].to_string(index=False)
)


# ============================================================
# 5. Macro feature lineage
# ============================================================

audit = audit.merge(
    macro[["Date", "VIX"]],
    on="Date",
    how="left",
    validate="one_to_one"
)

audit["Macro_Matches_PIT"] = values_match(
    audit["VIX"],
    audit["VIX_Initial_Value"]
)

audit["Original_VIX_Change_5D"] = (
    audit["VIX"].diff(5)
)

audit["Conservative_VIX_Change_5D"] = (
    audit["Previous_Trading_Close"].diff(5)
)

audit["Closing_VIX_Change_5D"] = (
    audit["Reconciled_VIX_Close"].diff(5)
)

audit["Original_PIT_Endpoint_Affected"] = (
    audit["Observation_Release_Violation"]
    | audit["Observation_Release_Violation"]
    .shift(5, fill_value=False)
)

print("\nMacro Feature Lineage:")
print(
    "Macro VIX versus point-in-time VIX mismatches:",
    int((~audit["Macro_Matches_PIT"]).sum())
)


# ============================================================
# 6. Validate predictive feature dates
# ============================================================

previous_date_map = reference.set_index(
    "Date"
)["Previous_Trading_Date"]

prediction["Expected_Feature_Date"] = (
    prediction["Date"].map(previous_date_map)
)

prediction["Feature_Date_Valid"] = (
    prediction["Feature_As_Of_Date"]
    == prediction["Expected_Feature_Date"]
)

prediction["Feature_Strictly_Prior"] = (
    prediction["Feature_As_Of_Date"]
    < prediction["Date"]
)

feature_source = audit.set_index("Date")

prediction["Reconstructed_Original_VIX_Change"] = (
    prediction["Feature_As_Of_Date"].map(
        feature_source["Original_VIX_Change_5D"]
    )
)

prediction["Conservative_VIX_Change"] = (
    prediction["Feature_As_Of_Date"].map(
        feature_source["Conservative_VIX_Change_5D"]
    )
)

prediction["Closing_VIX_Change"] = (
    prediction["Feature_As_Of_Date"].map(
        feature_source["Closing_VIX_Change_5D"]
    )
)

prediction["PIT_Endpoint_Affected"] = (
    prediction["Feature_As_Of_Date"]
    .map(feature_source["Original_PIT_Endpoint_Affected"])
    .fillna(False)
    .astype(bool)
)

prediction["Original_Feature_Reproduced"] = (
    values_match(
        prediction["Prior_VIX_Change_5D"],
        prediction["Reconstructed_Original_VIX_Change"]
    )
)

prediction["Conservative_Feature_Matches"] = (
    values_match(
        prediction["Prior_VIX_Change_5D"],
        prediction["Conservative_VIX_Change"]
    )
)

prediction["Closing_Feature_Matches"] = (
    values_match(
        prediction["Prior_VIX_Change_5D"],
        prediction["Closing_VIX_Change"]
    )
)

prediction["Conservative_Feature_Difference_PP"] = (
    prediction["Conservative_VIX_Change"]
    - prediction["Prior_VIX_Change_5D"]
)


# ============================================================
# 7. Predictive timing summary
# ============================================================

print("\nPredictive Feature Timing Validation:")

print(
    "Total predictive observations:",
    len(prediction)
)

print(
    "Incorrect feature dates:",
    int((~prediction["Feature_Date_Valid"]).sum())
)

print(
    "Non-prior feature dates:",
    int((~prediction["Feature_Strictly_Prior"]).sum())
)

print(
    "Original VIX features reproduced:",
    int(prediction["Original_Feature_Reproduced"].sum())
)

print(
    "Original VIX feature reproduction failures:",
    int((~prediction["Original_Feature_Reproduced"]).sum())
)

print(
    "Prediction rows with affected PIT endpoints:",
    int(prediction["PIT_Endpoint_Affected"].sum())
)

print(
    "Conservative feature mismatches:",
    int((~prediction["Conservative_Feature_Matches"]).sum())
)

print(
    "Prior closing feature matches:",
    int(prediction["Closing_Feature_Matches"].sum())
)


# ============================================================
# 8. Impact by forecasting sample
# ============================================================

daily = prediction.drop_duplicates(
    subset=["Date"]
).copy()

daily["Conservative_Feature_Changed"] = (
    ~daily["Conservative_Feature_Matches"]
)

daily["Absolute_Feature_Difference_PP"] = (
    daily["Conservative_Feature_Difference_PP"].abs()
)

summary = daily.groupby("Sample").agg(
    Trading_Days=("Date", "size"),
    Affected_PIT_Endpoints=("PIT_Endpoint_Affected", "sum"),
    Changed_VIX_Features=("Conservative_Feature_Changed", "sum"),
    Mean_Absolute_Difference_PP=(
        "Absolute_Feature_Difference_PP",
        "mean"
    ),
    Maximum_Absolute_Difference_PP=(
        "Absolute_Feature_Difference_PP",
        "max"
    )
)

print("\nVIX Feature Impact by Forecasting Sample:")

print(summary.round(6).to_string())


# ============================================================
# 9. Inspect original VIX observation history
# ============================================================

history_path = (
    PROCESSED / "vix_observation_history.csv"
)

if history_path.exists():

    history = pd.read_csv(history_path)

    print("\nOriginal VIX Observation History Columns:")
    print(history.columns.tolist())

    print("\nOriginal VIX Observation History Examples:")
    print(history.head(10).to_string(index=False))


# ============================================================
# 10. Identify original processing scripts
# ============================================================

print("\nRelevant Processing Scripts:")

for path in sorted((ROOT / "src").glob("*.py")):

    if path.name == Path(__file__).name:
        continue

    source = path.read_text(
        encoding="utf-8",
        errors="replace"
    )

    if (
        "vix_observation_history.csv" in source
        or "point_in_time_data.csv" in source
    ):
        print(path.name)


# ============================================================
# 11. Save diagnostic outputs
# ============================================================

audit.to_csv(
    PROCESSED / "vix_feature_lineage_audit.csv",
    index=False
)

prediction.to_csv(
    PROCESSED / "predictive_vix_timing_audit.csv",
    index=False
)

summary.to_csv(
    PROCESSED / "predictive_vix_impact_summary.csv"
)

print("\nDatasets Saved: 3")

print("Original research datasets overwritten: False")

print("\nVIX feature lineage audit successfully completed.")
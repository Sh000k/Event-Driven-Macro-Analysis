from pathlib import Path

import numpy as np
import pandas as pd


# ============================================================
# 1. Configuration
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

PROCESSED = ROOT / "data" / "processed"
RAW = ROOT / "data" / "raw"

OUTPUT = ROOT / "data" / "audit" / "vix_sensitivity"
OUTPUT.mkdir(parents=True, exist_ok=True)


# ============================================================
# 2. Load original datasets
# ============================================================

macro = pd.read_csv(
    PROCESSED / "macro_features.csv",
    parse_dates=["Date"]
).sort_values("Date").reset_index(drop=True)

prediction = pd.read_csv(
    PROCESSED / "daily_prediction_dataset.csv",
    parse_dates=["Date", "Feature_As_Of_Date"]
)

reference = pd.read_csv(
    RAW / "VIX_History.csv"
)

reference["Date"] = pd.to_datetime(
    reference["DATE"]
)

reference["VIX_Close"] = pd.to_numeric(
    reference["CLOSE"],
    errors="coerce"
)

reference = (
    reference[["Date", "VIX_Close"]]
    .dropna()
    .sort_values("Date")
    .reset_index(drop=True)
)

assert not macro["Date"].duplicated().any()
assert not reference["Date"].duplicated().any()


# ============================================================
# 3. Assign strictly prior VIX closing observations
# ============================================================

reference = reference.rename(
    columns={"Date": "VIX_Reference_Date"}
)

# Inspect differences between the two calendars

unrestricted = pd.merge_asof(
    macro[["Date"]],
    reference,
    left_on="Date",
    right_on="VIX_Reference_Date",
    direction="backward",
    allow_exact_matches=False
)

unrestricted["Expected_Previous_Trading_Date"] = (
    macro["Date"].shift(1)
)

calendar_issues = unrestricted.iloc[1:].loc[
    unrestricted.iloc[1:]["VIX_Reference_Date"]
    != unrestricted.iloc[1:]["Expected_Previous_Trading_Date"]
]

print("\nOriginal Calendar Mismatches:")
print(len(calendar_issues))

print(
    calendar_issues.to_string(index=False)
)


# Construct exact previous project trading dates

expected_previous_date = macro["Date"].shift(1)

first_prior_observations = reference.loc[
    reference["VIX_Reference_Date"]
    < macro["Date"].iloc[0]
]

assert not first_prior_observations.empty

expected_previous_date.iloc[0] = (
    first_prior_observations["VIX_Reference_Date"].max()
)


# Match VIX using the project's trading calendar

aligned = macro[["Date"]].copy()

aligned["VIX_Reference_Date"] = expected_previous_date

aligned = aligned.merge(
    reference,
    on="VIX_Reference_Date",
    how="left",
    validate="many_to_one"
)

missing_reference_values = (
    aligned["VIX_Close"].isna().sum()
)

timing_violations = (
    aligned["VIX_Reference_Date"]
    >= aligned["Date"]
).sum()

calendar_mismatches = (
    aligned["VIX_Reference_Date"] 
    != expected_previous_date
).sum()

print("\nCorrected Calendar Validation:")

print(
    "Missing reference values:",
    int(missing_reference_values)
)

print(
    "Timing violations:",
    int(timing_violations)
)

print(
    "Remaining calendar mismatches:",
    int(calendar_mismatches)
)

assert missing_reference_values == 0
assert timing_violations == 0
assert calendar_mismatches == 0


# ============================================================
# 4. Construct candidate macro dataset
# ============================================================

macro_candidate = macro.copy()

macro_candidate["VIX"] = aligned["VIX_Close"]

original_vix_feature = (
    macro["VIX"]
    .diff(5)
    .shift(1)
    / 5
)

reconciled_vix_feature = (
    macro_candidate["VIX"]
    .diff(5)
    .shift(1)
    / 5
)

original_feature_map = pd.Series(
    original_vix_feature.to_numpy(),
    index=macro["Date"]
)

reconciled_feature_map = pd.Series(
    reconciled_vix_feature.to_numpy(),
    index=macro["Date"]
)


# ============================================================
# 5. Construct candidate predictive dataset
# ============================================================

prediction_candidate = prediction.copy()

reconstructed_original = prediction["Date"].map(
    original_feature_map
)

original_reproduced = np.isclose(
    reconstructed_original,
    prediction["Prior_VIX_Change_5D"],
    atol=1e-8,
    rtol=0
)

assert original_reproduced.all()

prediction_candidate["Prior_VIX_Change_5D"] = (
    prediction_candidate["Date"].map(
        reconciled_feature_map
    )
)

assert prediction_candidate[
    "Prior_VIX_Change_5D"
].notna().all()

changed = ~np.isclose(
    prediction["Prior_VIX_Change_5D"],
    prediction_candidate["Prior_VIX_Change_5D"],
    atol=1e-8,
    rtol=0
)


# ============================================================
# 6. Verify unrelated features are unchanged
# ============================================================

other_columns = [
    column
    for column in prediction.columns
    if column != "Prior_VIX_Change_5D"
]

other_features_unchanged = prediction[
    other_columns
].equals(
    prediction_candidate[other_columns]
)

assert other_features_unchanged


# ============================================================
# 7. Construct change audit
# ============================================================

audit = prediction[
    ["Date", "Asset", "Sample"]
].copy()

audit["Original_VIX_Feature"] = (
    prediction["Prior_VIX_Change_5D"]
)

audit["Reconciled_VIX_Feature"] = (
    prediction_candidate["Prior_VIX_Change_5D"]
)

audit["Feature_Changed"] = changed

daily_audit = audit.drop_duplicates(
    subset=["Date"]
)

summary = daily_audit.groupby("Sample").agg(
    Trading_Days=("Date", "size"),
    Changed_Features=("Feature_Changed", "sum")
)

summary["Changed_Pct"] = (
    summary["Changed_Features"]
    / summary["Trading_Days"]
    * 100
)


# ============================================================
# 8. Save separate sensitivity datasets
# ============================================================

macro_candidate.to_csv(
    OUTPUT / "macro_features.csv",
    index=False
)

prediction_candidate.to_csv(
    OUTPUT / "daily_prediction_dataset.csv",
    index=False
)

audit.to_csv(
    OUTPUT / "vix_feature_change_audit.csv",
    index=False
)


# ============================================================
# 9. Print validation results
# ============================================================

print("\nReconciled Macro Dataset Shape:")
print(macro_candidate.shape)

print("\nReconciled Predictive Dataset Shape:")
print(prediction_candidate.shape)

print("\nReference Timing Violations:")
print(int(timing_violations))

print("\nReference Calendar Mismatches:")
print(int(calendar_mismatches))

print("\nOriginal Feature Reproduction Failures:")
print(int((~original_reproduced).sum()))

print("\nChanged Predictive Observations:")
print(int(changed.sum()))

print("\nOther Predictive Columns Unchanged:")
print(other_features_unchanged)

print("\nFeature Changes by Sample:")
print(summary.round(4).to_string())

print("\nOutput Directory:")
print(OUTPUT)

print("\nOriginal Research Datasets Overwritten: False")

print("\nReconciled VIX Candidate Construction Completed.")
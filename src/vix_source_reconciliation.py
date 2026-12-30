
from pathlib import Path
import hashlib

import numpy as np
import pandas as pd


# ============================================================
# 1. Configuration
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

RAW = ROOT / "data" / "raw"
PROCESSED = ROOT / "data" / "processed"

SOURCE_FILE = RAW / "VIX_History.csv"

MATCH_TOLERANCE = 1e-6


# ============================================================
# 2. Load independent retrieval of historical VIX data
# ============================================================

reference = pd.read_csv(SOURCE_FILE)

print("Reference Dataset Shape:")
print(reference.shape)

print("\nReference Columns:")
print(reference.columns.tolist())

reference.columns = (
    reference.columns
    .str.strip()
    .str.upper()
)

reference = reference[
    ["DATE", "CLOSE"]
].rename(columns={
    "DATE": "Date",
    "CLOSE": "Reference_VIX_Close",
})

reference["Date"] = pd.to_datetime(
    reference["Date"],
    errors="raise",
)

reference["Reference_VIX_Close"] = pd.to_numeric(
    reference["Reference_VIX_Close"],
    errors="coerce",
)

reference = reference.dropna()

if reference["Date"].duplicated().any():

    raise ValueError(
        "Duplicate dates in reference VIX dataset."
    )

if (reference["Reference_VIX_Close"] <= 0).any():

    raise ValueError(
        "Nonpositive VIX values in reference dataset."
    )


# ============================================================
# 3. Recover the original VIX observations
# ============================================================

pit = pd.read_csv(
    PROCESSED / "point_in_time_data.csv"
)

original = pit[
    ["VIX_Observation_Date", "VIX_Initial_Value"]
].rename(columns={
    "VIX_Observation_Date": "Date",
    "VIX_Initial_Value": "Original_VIX_Close",
})

original["Date"] = pd.to_datetime(
    original["Date"],
    errors="coerce",
)

original["Original_VIX_Close"] = pd.to_numeric(
    original["Original_VIX_Close"],
    errors="coerce",
)

original = original.dropna()

conflicts = (
    original.groupby("Date")["Original_VIX_Close"]
    .nunique()
    .gt(1)
    .sum()
)

if conflicts:

    raise ValueError(
        f"Conflicting original VIX observations: {conflicts}"
    )

original = original.drop_duplicates("Date")


# ============================================================
# 4. Construct common research-period trading dates
# ============================================================

market = pd.read_csv(
    PROCESSED / "market_returns.csv",
    parse_dates=["Date"],
)

dates = market[["Date"]].copy()

assert not dates["Date"].duplicated().any()

audit = dates.merge(
    original,
    on="Date",
    how="left",
    validate="one_to_one",
)

audit = audit.merge(
    reference,
    on="Date",
    how="left",
    validate="one_to_one",
)

audit = audit.sort_values(
    "Date"
).reset_index(drop=True)


# ============================================================
# 5. Compare original and reference observations
# ============================================================

original_available = (
    audit["Original_VIX_Close"].notna()
)

reference_available = (
    audit["Reference_VIX_Close"].notna()
)

both_available = (
    original_available & reference_available
)

audit["Absolute_Difference"] = (
    audit["Original_VIX_Close"]
    - audit["Reference_VIX_Close"]
).abs()

matching = (
    both_available
    & (
        audit["Absolute_Difference"]
        <= MATCH_TOLERANCE
    )
)

mismatching = (
    both_available
    & (
        audit["Absolute_Difference"]
        > MATCH_TOLERANCE
    )
)

recoverable = (
    ~original_available
    & reference_available
)

original_only = (
    original_available
    & ~reference_available
)

both_missing = (
    ~original_available
    & ~reference_available
)

audit["Reconciliation_Status"] = np.select(
    [
        matching,
        mismatching,
        recoverable,
        original_only,
        both_missing,
    ],
    [
        "Matching Values",
        "Conflicting Values",
        "Recoverable From Reference",
        "Original Only",
        "Both Missing",
    ],
    default="Unknown",
)


# ============================================================
# 6. Construct a candidate reconciled dataset
# ============================================================

# Preserve the original observation wherever available.
# Recover missing observations only from an exact date match.

audit["Reconciled_VIX_Close"] = (
    audit["Original_VIX_Close"]
    .combine_first(
        audit["Reference_VIX_Close"]
    )
)

# Do not silently resolve conflicting values.

audit.loc[
    mismatching,
    "Reconciled_VIX_Close",
] = np.nan

audit["Reconciled_Source"] = np.select(
    [
        matching,
        recoverable,
        original_only,
        mismatching,
    ],
    [
        "Original - Reference Confirmed",
        "Cboe Historical CSV",
        "Original - Not Confirmed",
        "Unresolved Conflict",
    ],
    default="Missing",
)


# ============================================================
# 7. Reconciliation diagnostics
# ============================================================

print("\nResearch Period:")
print(audit["Date"].min())
print(audit["Date"].max())

print("\nReconciliation Status:")
print(
    audit["Reconciliation_Status"].value_counts()
)

print("\nRecovered VIX Observations:")

print(
    audit.loc[
        recoverable,
        [
            "Date",
            "Original_VIX_Close",
            "Reference_VIX_Close",
            "Reconciled_VIX_Close",
        ],
    ].to_string(index=False)
)

print("\nConflicting VIX Observations:")

print(
    audit.loc[
        mismatching,
        [
            "Date",
            "Original_VIX_Close",
            "Reference_VIX_Close",
            "Absolute_Difference",
        ],
    ].to_string(index=False)
)

print("\nUnresolved Research Dates:")

print(
    audit.loc[
        audit["Reconciled_VIX_Close"].isna(),
        [
            "Date",
            "Reconciliation_Status",
        ],
    ].to_string(index=False)
)


# ============================================================
# 8. Source audit and validation
# ============================================================

source_hash = hashlib.sha256(
    SOURCE_FILE.read_bytes()
).hexdigest()

summary = {
    "Reference_Source": "Cboe Historical VIX CSV",
    "Reference_SHA256": source_hash,
    "Research_Trading_Days": len(audit),
    "Original_Observations": int(
        original_available.sum()
    ),
    "Reference_Observations": int(
        reference_available.sum()
    ),
    "Common_Observations": int(
        both_available.sum()
    ),
    "Matching_Observations": int(
        matching.sum()
    ),
    "Mismatching_Observations": int(
        mismatching.sum()
    ),
    "Original_Missing_Observations": int(
        (~original_available).sum()
    ),
    "Recovered_Missing_Observations": int(
        recoverable.sum()
    ),
    "Remaining_Missing_Observations": int(
        audit["Reconciled_VIX_Close"].isna().sum()
    ),
    "Maximum_Absolute_Difference": (
        audit["Absolute_Difference"].max()
    ),
    "Reconciled_Coverage_Pct": (
        audit["Reconciled_VIX_Close"].notna().mean()
        * 100
    ),
    "Duplicate_Research_Dates": int(
        audit["Date"].duplicated().sum()
    ),
}

print("\nFinal VIX Reconciliation Summary:")

for key, value in summary.items():

    print(f"{key}: {value}")


# ============================================================
# 9. Save audit and candidate outputs
# ============================================================

audit.to_csv(
    PROCESSED / "vix_source_reconciliation.csv",
    index=False,
)

pd.DataFrame([summary]).to_csv(
    PROCESSED / "vix_source_reconciliation_summary.csv",
    index=False,
)

candidate = audit[
    [
        "Date",
        "Reconciled_VIX_Close",
        "Reconciled_Source",
    ]
].copy()

candidate.to_csv(
    PROCESSED / "vix_reconciled_daily_candidate.csv",
    index=False,
)

print("\nDatasets Saved: 3")

if mismatching.any():

    print(
        "\nWARNING: Conflicting source values require review."
    )

elif candidate["Reconciled_VIX_Close"].isna().any():

    print(
        "\nWARNING: Some VIX observations remain missing."
    )

else:

    print(
        "\nVIX source reconciliation successfully completed."
    )




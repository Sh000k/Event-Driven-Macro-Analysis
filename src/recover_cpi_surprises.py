from pathlib import Path

import numpy as np
import pandas as pd


# ============================================================
# 1. CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"

OUTPUT_FILE = (
    PROCESSED_DIR / "cpi_surprises_validated.csv"
)

REQUIRED_COLUMNS = [
    "Release_Date",
    "Headline_Surprise_PP",
    "Core_Surprise_PP"
]

SURPRISE_COLUMNS = REQUIRED_COLUMNS[1:]


# ============================================================
# 2. ESTABLISH EXPECTED HISTORICAL COVERAGE
# ============================================================

calendar = pd.read_csv(
    PROCESSED_DIR / "economic_event_calendar.csv"
)

calendar["Release_Date"] = pd.to_datetime(
    calendar["Release_Date"]
).dt.normalize()

calendar_dates = pd.DatetimeIndex(
    calendar.loc[
        calendar["Event_Type"] == "CPI",
        "Release_Date"
    ].unique()
).sort_values()

# Previously identified missing forecast records
expected_missing_dates = pd.to_datetime([
    "2025-04-10",
    "2025-05-13",
    "2025-06-11",
    "2025-07-15",
    "2025-08-12",
    "2025-09-11",
    "2025-10-24",
    "2025-12-18"
])

expected_available_dates = calendar_dates.difference(
    expected_missing_dates
)

print("\nExpected CPI Calendar Events:")
print(len(calendar_dates))

print("\nExpected Complete Surprise Observations:")
print(len(expected_available_dates))

if len(expected_available_dates) != 63:

    raise ValueError(
        "CPI calendar differs from our previously "
        "validated research sample."
    )


# ============================================================
# 3. SEARCH EXISTING PROCESSED DATASETS
# ============================================================

diagnostics = []

valid_sources = {}

for file in sorted(PROCESSED_DIR.glob("*.csv")):

    if file == OUTPUT_FILE:

        continue

    try:

        header = pd.read_csv(
            file,
            nrows=0
        ).columns

    except (ValueError, OSError, UnicodeError):

        continue

    if not set(REQUIRED_COLUMNS).issubset(header):

        continue

    df = pd.read_csv(
        file,
        usecols=REQUIRED_COLUMNS
    )

    df["Release_Date"] = pd.to_datetime(
        df["Release_Date"],
        errors="coerce"
    ).dt.normalize()

    for column in SURPRISE_COLUMNS:

        df[column] = pd.to_numeric(
            df[column],
            errors="coerce"
        )

    df = df.loc[
        df["Release_Date"].isin(calendar_dates)
    ].copy()

    headline_coverage = df.loc[
        np.isfinite(df["Headline_Surprise_PP"]),
        "Release_Date"
    ].nunique()

    core_coverage = df.loc[
        np.isfinite(df["Core_Surprise_PP"]),
        "Release_Date"
    ].nunique()

    complete = df.loc[
        np.isfinite(
            df[SURPRISE_COLUMNS].to_numpy(dtype=float)
        ).all(axis=1)
    ].copy()

    # Remove negligible floating-point differences.
    complete[SURPRISE_COLUMNS] = (
        complete[SURPRISE_COLUMNS].round(10)
    )

    conflicting_dates = (
        complete.groupby("Release_Date")
        [SURPRISE_COLUMNS]
        .nunique()
        .gt(1)
        .any(axis=1)
        .sum()
    )

    complete = (
        complete.drop_duplicates()
        .sort_values("Release_Date")
        .reset_index(drop=True)
    )

    available_dates = pd.DatetimeIndex(
        complete["Release_Date"].unique()
    )

    missing_expected_dates = (
        expected_available_dates.difference(
            available_dates
        )
    )

    unexpected_dates = (
        available_dates.difference(
            expected_available_dates
        )
    )


    # ========================================================
    # 4. CHECK PREVIOUSLY VALIDATED CPI EXAMPLES
    # ========================================================

    reference_examples = {
        "2020-01-14": [0.0, -0.1],
        "2020-02-13": [-0.1, 0.0],
        "2024-05-15": [-0.1, 0.0]
    }

    reference_tests_passed = True

    for date, reference in reference_examples.items():

        selected = complete.loc[
            complete["Release_Date"]
            == pd.Timestamp(date),
            SURPRISE_COLUMNS
        ]

        if len(selected) != 1:

            reference_tests_passed = False

            continue

        if not np.allclose(
            selected.to_numpy()[0],
            reference,
            atol=1e-9,
            rtol=0
        ):

            reference_tests_passed = False

    source_passed = (
        conflicting_dates == 0
        and len(missing_expected_dates) == 0
        and len(unexpected_dates) == 0
        and reference_tests_passed
        and len(complete) == 63
    )

    diagnostics.append({
        "Filename": file.name,
        "Rows": len(df),
        "Headline_Coverage": headline_coverage,
        "Core_Coverage": core_coverage,
        "Complete_Unique_Dates":
            available_dates.nunique(),
        "Conflicting_Dates":
            int(conflicting_dates),
        "Missing_Expected_Dates":
            len(missing_expected_dates),
        "Unexpected_Complete_Dates":
            len(unexpected_dates),
        "Reference_Tests_Passed":
            reference_tests_passed,
        "Source_Validated":
            source_passed
    })

    if source_passed:

        valid_sources[file.name] = complete


# ============================================================
# 5. PRINT SOURCE DIAGNOSTICS
# ============================================================

diagnostics_df = pd.DataFrame(diagnostics)

print("\nCPI Surprise Source Diagnostics:")

if diagnostics_df.empty:

    print("No matching CPI surprise datasets found.")

else:

    print(
        diagnostics_df.to_string(index=False)
    )

diagnostics_df.to_csv(
    PROCESSED_DIR / "cpi_source_recovery_diagnostics.csv",
    index=False
)

if not valid_sources:

    print(
        "\nNo existing file reproduced the previously "
        "validated 63 CPI surprises."
    )

    print(
        "The original data has not been modified."
    )

    raise SystemExit(1)


# ============================================================
# 6. CROSS-CHECK QUALIFYING DATASETS
# ============================================================

source_names = list(valid_sources.keys())

reference_source = source_names[0]

reference_df = valid_sources[reference_source]

for name in source_names[1:]:

    comparison = valid_sources[name]

    if not np.allclose(
        reference_df[SURPRISE_COLUMNS].to_numpy(),
        comparison[SURPRISE_COLUMNS].to_numpy(),
        atol=1e-9,
        rtol=0
    ):

        raise ValueError(
            f"Conflicting validated sources: "
            f"{reference_source} and {name}"
        )


# ============================================================
# 7. CONSTRUCT THE VALIDATED CPI DATASET
# ============================================================

validated_cpi = pd.DataFrame({
    "Release_Date": calendar_dates
})

validated_cpi = validated_cpi.merge(
    reference_df,
    on="Release_Date",
    how="left",
    validate="one_to_one"
)

validated_cpi["Complete_Surprise_Data"] = (
    validated_cpi[SURPRISE_COLUMNS]
    .notna()
    .all(axis=1)
)

validated_cpi.to_csv(
    OUTPUT_FILE,
    index=False
)

print("\nValidated Source:")
print(reference_source)

print("\nAll Consistent Qualifying Sources:")
print(source_names)

print("\nValidated CPI Dataset Shape:")
print(validated_cpi.shape)

print("\nComplete CPI Surprise Observations:")

print(
    validated_cpi["Complete_Surprise_Data"].sum()
)

print("\nMissing CPI Surprise Dates:")

print(
    validated_cpi.loc[
        ~validated_cpi["Complete_Surprise_Data"],
        "Release_Date"
    ].dt.strftime("%Y-%m-%d").to_string(index=False)
)

print("\nCalibration Period Surprise Coverage:")

calibration = validated_cpi.loc[
    validated_cpi["Release_Date"].between(
        "2021-01-01",
        "2024-12-31"
    )
]

print(
    calibration[SURPRISE_COLUMNS]
    .notna()
    .sum()
)

print("\nValidated CPI Surprises Saved To:")

print(OUTPUT_FILE)

print("\nCPI source recovery successfully completed.")



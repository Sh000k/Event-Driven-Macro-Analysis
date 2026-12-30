import pandas as pd
from pathlib import Path


# ==========================================
# 1. Load existing data
# ==========================================

raw_dir = Path("data/raw")
processed_dir = Path("data/processed")

raw_df = pd.read_csv(
    raw_dir / "forex_factory_cache.csv",
    dtype=str,
    usecols=[
        "DateTime",
        "Currency",
        "Event",
        "Actual",
        "Forecast",
        "Previous"
    ]
)

calendar = pd.read_csv(
    processed_dir / "economic_event_calendar.csv"
)

calendar["Release_Date"] = pd.to_datetime(
    calendar["Release_Date"]
)

cpi_calendar = calendar[
    calendar["Event_Type"] == "CPI"
][[
    "Observation_Date",
    "Release_Date",
    "Candidate_Event_Trading_Date"
]].copy()


# ==========================================
# 2. Extract relevant CPI records
# ==========================================

source = raw_df[
    (raw_df["Currency"].str.strip() == "USD")
    & raw_df["Event"].str.strip().isin([
        "CPI m/m",
        "Core CPI m/m"
    ])
].copy()

source["Event"] = source["Event"].str.strip()


# ==========================================
# 3. Preserve original calendar date
# ==========================================

source["Source_Calendar_Date"] = pd.to_datetime(
    source["DateTime"].str.slice(0, 10),
    format="%Y-%m-%d",
    errors="coerce"
)

source["DateTime_UTC"] = pd.to_datetime(
    source["DateTime"],
    format="mixed",
    utc=True,
    errors="coerce"
)

source["Converted_US_Date"] = (
    source["DateTime_UTC"]
    .dt.tz_convert("America/New_York")
    .dt.tz_localize(None)
    .dt.normalize()
)

source = source[
    source["Source_Calendar_Date"].between(
        "2020-01-01",
        "2025-12-31"
    )
].copy()


# ==========================================
# 4. Parse actual and forecast values
# ==========================================

def convert_percentage(series):

    return pd.to_numeric(
        series.str.strip()
        .str.replace("%", "", regex=False)
        .str.replace("−", "-", regex=False),
        errors="coerce"
    )


source["Actual_Pct"] = convert_percentage(
    source["Actual"]
)

source["Forecast_Pct"] = convert_percentage(
    source["Forecast"]
)

source["Previous_Pct"] = convert_percentage(
    source["Previous"]
)

source["Numeric_Pair_Available"] = (
    source["Actual_Pct"].notna()
    & source["Forecast_Pct"].notna()
)


# ==========================================
# 5. Compare alternative date conventions
# ==========================================

official_dates = cpi_calendar[
    "Release_Date"
]

source["Original_Date_Match"] = (
    source["Source_Calendar_Date"]
    .isin(official_dates)
)

source["Converted_Date_Match"] = (
    source["Converted_US_Date"]
    .isin(official_dates)
)

source["Date_Shift_Flag"] = (
    source["Source_Calendar_Date"]
    != source["Converted_US_Date"]
)

diagnostics = (
    source.groupby("Event")
    .agg(
        Source_Records=("Event", "count"),

        Valid_Numeric_Pairs=(
            "Numeric_Pair_Available", "sum"
        ),

        Original_Date_Matches=(
            "Original_Date_Match", "sum"
        ),

        Converted_Date_Matches=(
            "Converted_Date_Match", "sum"
        ),

        Date_Shifts=("Date_Shift_Flag", "sum")
    )
)

print("\nDate Alignment Diagnostics:")
print(diagnostics.to_string())


# ==========================================
# 6. Inspect shifted timestamps
# ==========================================

print("\nExamples of Shifted Dates:")

shifted = source[
    source["Date_Shift_Flag"]
][[
    "Event",
    "DateTime",
    "Source_Calendar_Date",
    "Converted_US_Date",
    "Actual_Pct",
    "Forecast_Pct"
]]

print(shifted.head(15).to_string(index=False))


# ==========================================
# 7. Construct candidate corrected dataset
# ==========================================

corrected = cpi_calendar.copy()

indicators = {
    "CPI m/m": "Headline",
    "Core CPI m/m": "Core"
}

for event_name, prefix in indicators.items():

    indicator_df = source[
        source["Event"] == event_name
    ][[
        "Source_Calendar_Date",
        "DateTime",
        "Converted_US_Date",
        "Actual_Pct",
        "Forecast_Pct",
        "Previous_Pct",
        "Date_Shift_Flag"
    ]].drop_duplicates()

    if indicator_df[
        "Source_Calendar_Date"
    ].duplicated().any():

        raise ValueError(
            f"Conflicting {event_name} records."
        )

    indicator_df = indicator_df.rename(
        columns={
            "Source_Calendar_Date": "Release_Date",

            "DateTime":
                f"{prefix}_Source_Timestamp",

            "Converted_US_Date":
                f"{prefix}_Converted_US_Date",

            "Actual_Pct":
                f"{prefix}_Actual_Pct",

            "Forecast_Pct":
                f"{prefix}_Forecast_Pct",

            "Previous_Pct":
                f"{prefix}_Previous_Pct",

            "Date_Shift_Flag":
                f"{prefix}_Date_Shift_Flag"
        }
    )

    corrected = pd.merge(
        corrected,
        indicator_df,
        on="Release_Date",
        how="left",
        validate="one_to_one"
    )


# ==========================================
# 8. Recalculate surprises
# ==========================================

for prefix in ["Headline", "Core"]:

    surprise_column = f"{prefix}_Surprise_PP"
    category_column = f"{prefix}_Surprise_Type"

    corrected[surprise_column] = (
        corrected[f"{prefix}_Actual_Pct"]
        - corrected[f"{prefix}_Forecast_Pct"]
    ).round(4)

    corrected[category_column] = "Missing Data"

    corrected.loc[
        corrected[surprise_column] > 0,
        category_column
    ] = "Upside Surprise"

    corrected.loc[
        corrected[surprise_column] < 0,
        category_column
    ] = "Downside Surprise"

    corrected.loc[
        corrected[surprise_column] == 0,
        category_column
    ] = "In Line"


# ==========================================
# 9. Validate corrected results
# ==========================================

print("\nCorrected Headline CPI Coverage:")
print(corrected["Headline_Surprise_PP"].notna().sum())

print("\nCorrected Core CPI Coverage:")
print(corrected["Core_Surprise_PP"].notna().sum())

print("\nHeadline Surprise Distribution:")
print(corrected["Headline_Surprise_Type"].value_counts())

print("\nCore Surprise Distribution:")
print(corrected["Core_Surprise_Type"].value_counts())

display_columns = [
    "Release_Date",
    "Headline_Actual_Pct",
    "Headline_Forecast_Pct",
    "Headline_Surprise_PP",
    "Core_Actual_Pct",
    "Core_Forecast_Pct",
    "Core_Surprise_PP"
]

print("\nFirst Ten Corrected Observations:")

print(
    corrected[display_columns]
    .head(10)
    .to_string(index=False)
)

print("\nValidation Example — 15 May 2024:")

print(
    corrected.loc[
        corrected["Release_Date"]
        == pd.Timestamp("2024-05-15"),
        display_columns
    ].to_string(index=False)
)

print("\nRemaining Missing Headline Surprises:")

print(
    corrected.loc[
        corrected["Headline_Surprise_PP"].isna(),
        "Release_Date"
    ].to_string(index=False)
)


# ==========================================
# 10. Save diagnostic and candidate datasets
# ==========================================

source.to_csv(
    processed_dir / "cpi_forecast_date_audit.csv",
    index=False
)

corrected.to_csv(
    processed_dir / "cpi_surprises_repaired.csv",
    index=False
)

print("\nDate alignment investigation complete.")



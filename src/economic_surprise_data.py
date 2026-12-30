import pandas as pd
import requests
from pathlib import Path


# ==========================================
# 1. Define file paths
# ==========================================

raw_dir = Path("data/raw")
processed_dir = Path("data/processed")

raw_dir.mkdir(parents=True, exist_ok=True)

raw_file = raw_dir / "forex_factory_cache.csv"

source_url = (
    "https://huggingface.co/datasets/"
    "Ehsanrs2/Forex_Factory_Calendar/"
    "resolve/main/forex_factory_cache.csv"
)


# ==========================================
# 2. Download historical calendar
# ==========================================

if not raw_file.exists():

    print("Downloading historical forecast data...")

    temporary_file = raw_file.with_suffix(".part")

    with requests.get(
        source_url,
        stream=True,
        timeout=(15, 120)
    ) as response:

        response.raise_for_status()

        with open(temporary_file, "wb") as f:

            for chunk in response.iter_content(
                chunk_size=1024 * 1024
            ):

                if chunk:
                    f.write(chunk)

    temporary_file.replace(raw_file)

    print("Download complete.")

else:

    print("Historical forecast data already exists.")


# ==========================================
# 3. Load historical economic data
# ==========================================

columns = [
    "DateTime",
    "Currency",
    "Event",
    "Actual",
    "Forecast",
    "Previous"
]

raw_df = pd.read_csv(
    raw_file,
    usecols=columns,
    dtype=str
)

print("\nRaw Dataset Shape:")
print(raw_df.shape)


# ==========================================
# 4. Convert timestamps
# ==========================================

raw_df["DateTime_UTC"] = pd.to_datetime(
    raw_df["DateTime"],
    format="mixed",
    utc=True,
    errors="coerce"
)

raw_df["Release_Date"] = (
    raw_df["DateTime_UTC"]
    .dt.tz_convert("America/New_York")
    .dt.tz_localize(None)
    .dt.normalize()
)


# ==========================================
# 5. Extract US headline and core CPI
# ==========================================

raw_df["Currency"] = (
    raw_df["Currency"].str.strip().str.upper()
)

raw_df["Event"] = raw_df["Event"].str.strip()

cpi_df = raw_df[
    (raw_df["Currency"] == "USD")
    & raw_df["Event"].isin([
        "CPI m/m",
        "Core CPI m/m"
    ])
].copy()

cpi_df = cpi_df[
    cpi_df["Release_Date"].between(
        "2020-01-01",
        "2025-12-31"
    )
].copy()


# ==========================================
# 6. Convert percentage strings
# ==========================================

def convert_percentage(series):

    cleaned = (
        series.str.strip()
        .str.replace("%", "", regex=False)
        .str.replace("−", "-", regex=False)
    )

    return pd.to_numeric(
        cleaned,
        errors="coerce"
    )


cpi_df["Actual_Pct"] = convert_percentage(
    cpi_df["Actual"]
)

cpi_df["Forecast_Pct"] = convert_percentage(
    cpi_df["Forecast"]
)

cpi_df["Previous_Pct"] = convert_percentage(
    cpi_df["Previous"]
)


# ==========================================
# 7. Check duplicate release records
# ==========================================

cpi_df = cpi_df[[
    "Release_Date",
    "DateTime_UTC",
    "Event",
    "Actual_Pct",
    "Forecast_Pct",
    "Previous_Pct"
]].drop_duplicates()

duplicates = cpi_df[
    cpi_df.duplicated(
        subset=["Release_Date", "Event"],
        keep=False
    )
]

if not duplicates.empty:

    print("\nConflicting Release Records:")
    print(duplicates.to_string(index=False))

    raise ValueError(
        "Multiple records found for a CPI release."
    )

print("\nForecast Records by Indicator:")
print(cpi_df["Event"].value_counts())


# ==========================================
# 8. Load our existing event calendar
# ==========================================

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
# 9. Merge headline and core CPI forecasts
# ==========================================

indicators = {
    "CPI m/m": "Headline",
    "Core CPI m/m": "Core"
}

surprises = cpi_calendar.copy()

for event_name, prefix in indicators.items():

    indicator_df = cpi_df[
        cpi_df["Event"] == event_name
    ][[
        "Release_Date",
        "DateTime_UTC",
        "Actual_Pct",
        "Forecast_Pct",
        "Previous_Pct"
    ]].copy()

    indicator_df = indicator_df.rename(
        columns={
            "DateTime_UTC": f"{prefix}_Timestamp_UTC",
            "Actual_Pct": f"{prefix}_Actual_Pct",
            "Forecast_Pct": f"{prefix}_Forecast_Pct",
            "Previous_Pct": f"{prefix}_Previous_Pct"
        }
    )

    surprises = pd.merge(
        surprises,
        indicator_df,
        on="Release_Date",
        how="left",
        validate="one_to_one"
    )


# ==========================================
# 10. Calculate economic surprises
# ==========================================

for prefix in ["Headline", "Core"]:

    column = f"{prefix}_Surprise_PP"

    surprises[column] = (
        surprises[f"{prefix}_Actual_Pct"]
        - surprises[f"{prefix}_Forecast_Pct"]
    ).round(4)


# ==========================================
# 11. Classify economic surprises
# ==========================================

for prefix in ["Headline", "Core"]:

    surprise_column = f"{prefix}_Surprise_PP"

    category_column = f"{prefix}_Surprise_Type"

    surprises[category_column] = "Missing Data"

    surprises.loc[
        surprises[surprise_column] > 0,
        category_column
    ] = "Upside Surprise"

    surprises.loc[
        surprises[surprise_column] < 0,
        category_column
    ] = "Downside Surprise"

    surprises.loc[
        surprises[surprise_column] == 0,
        category_column
    ] = "In Line"


# ==========================================
# 12. Display results
# ==========================================

print("\nEconomic Surprise Dataset Shape:")
print(surprises.shape)

print("\nHeadline CPI Coverage:")
print(surprises["Headline_Surprise_PP"].notna().sum())

print("\nCore CPI Coverage:")
print(surprises["Core_Surprise_PP"].notna().sum())

print("\nHeadline Surprise Distribution:")
print(surprises["Headline_Surprise_Type"].value_counts())

print("\nCore Surprise Distribution:")
print(surprises["Core_Surprise_Type"].value_counts())

display_columns = [
    "Release_Date",
    "Headline_Actual_Pct",
    "Headline_Forecast_Pct",
    "Headline_Surprise_PP",
    "Core_Actual_Pct",
    "Core_Forecast_Pct",
    "Core_Surprise_PP"
]

print("\nFirst Ten Observations:")

print(
    surprises[display_columns]
    .head(10)
    .to_string(index=False)
)

print("\nValidation Example — 15 May 2024:")

print(
    surprises.loc[
        surprises["Release_Date"] == pd.Timestamp(
            "2024-05-15"
        ),
        display_columns
    ].to_string(index=False)
)

print("\nDates Without Headline CPI Forecasts:")

print(
    surprises.loc[
        surprises["Headline_Surprise_PP"].isna(),
        "Release_Date"
    ].to_string(index=False)
)


# ==========================================
# 13. Save dataset
# ==========================================

output_file = processed_dir / "cpi_surprises.csv"

surprises.to_csv(output_file, index=False)

print(f"\nEconomic surprises saved to: {output_file}")
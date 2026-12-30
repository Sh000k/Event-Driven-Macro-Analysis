import pandas as pd
from pathlib import Path


# ==========================================
# 1. Load existing datasets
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

windows = pd.read_csv(
    processed_dir / "economic_event_windows.csv"
)

calendar["Release_Date"] = pd.to_datetime(
    calendar["Release_Date"]
)

windows["Release_Date"] = pd.to_datetime(
    windows["Release_Date"]
)


# ==========================================
# 2. Define economic indicators
# ==========================================

indicator_mapping = {
    "Advance GDP q/q": "GDP",
    "Unemployment Rate": "Unemployment",
    "Non-Farm Employment Change": "NFP",
    "Average Hourly Earnings m/m": "AHE"
}

event_mapping = {
    "GDP": "GDP",
    "Unemployment": "UNRATE",
    "NFP": "UNRATE",
    "AHE": "UNRATE"
}

unit_mapping = {
    "GDP": "Percentage points",
    "Unemployment": "Percentage points",
    "NFP": "Thousands of jobs",
    "AHE": "Percentage points"
}


# ==========================================
# 3. Extract relevant US announcements
# ==========================================

raw_df["Event"] = raw_df["Event"].str.strip()

source = raw_df[
    (raw_df["Currency"].str.strip() == "USD")
    & raw_df["Event"].isin(indicator_mapping)
].copy()

source["Indicator"] = (
    source["Event"].map(indicator_mapping)
)

# Preserve source calendar dates
# We do this to avoid our previous CPI timezone issue.

source["Release_Date"] = pd.to_datetime(
    source["DateTime"].str.slice(0, 10),
    format="%Y-%m-%d",
    errors="coerce"
)

source = source[
    source["Release_Date"].between(
        "2020-01-01",
        "2025-12-31"
    )
].copy()


# ==========================================
# 4. Create numerical conversion functions
# ==========================================

def parse_percentage(series):

    cleaned = (
        series.str.strip()
        .str.replace("%", "", regex=False)
        .str.replace("−", "-", regex=False)
    )

    return pd.to_numeric(
        cleaned,
        errors="coerce"
    )


def parse_payrolls(series):

    cleaned = (
        series.str.strip()
        .str.upper()
        .str.replace(",", "", regex=False)
        .str.replace("−", "-", regex=False)
    )

    numeric = pd.to_numeric(
        cleaned.str.replace(
            r"[KM]$", "", regex=True
        ),
        errors="coerce"
    )

    result = pd.Series(
        float("nan"),
        index=series.index
    )

    # K = thousands of jobs
    thousands = cleaned.str.endswith(
        "K", na=False
    )

    result.loc[thousands] = numeric[thousands]

    # M = millions of jobs
    # Convert millions into thousands
    millions = cleaned.str.endswith(
        "M", na=False
    )

    result.loc[millions] = numeric[millions] * 1000

    # Zero is unambiguous even without a suffix
    result.loc[cleaned.eq("0")] = 0

    return result


# ==========================================
# 5. Convert actual and forecast values
# ==========================================

for column in ["Actual", "Forecast", "Previous"]:

    source[f"{column}_Value"] = (
        parse_percentage(source[column])
    )

    payroll_mask = (
        source["Indicator"] == "NFP"
    )

    source.loc[
        payroll_mask,
        f"{column}_Value"
    ] = parse_payrolls(
        source.loc[payroll_mask, column]
    )


# ==========================================
# 6. Validate source records
# ==========================================

source = source[[
    "Indicator",
    "Release_Date",
    "DateTime",
    "Actual",
    "Forecast",
    "Actual_Value",
    "Forecast_Value",
    "Previous_Value"
]].drop_duplicates()

if source.duplicated(
    subset=["Indicator", "Release_Date"]
).any():

    print(
        source[
            source.duplicated(
                subset=["Indicator", "Release_Date"],
                keep=False
            )
        ].to_string(index=False)
    )

    raise ValueError(
        "Conflicting economic release records."
    )

print("\nSource Records by Indicator:")

print(source["Indicator"].value_counts())


# ==========================================
# 7. Match each indicator to our calendar
# ==========================================

surprise_frames = []

for indicator, event_type in event_mapping.items():

    event_calendar = calendar[
        calendar["Event_Type"] == event_type
    ][[
        "Event_Type",
        "Observation_Date",
        "Release_Date",
        "Initial_Value"
    ]].copy()

    event_calendar["Indicator"] = indicator

    indicator_source = source[
        source["Indicator"] == indicator
    ].copy()

    matched = pd.merge(
        event_calendar,
        indicator_source,
        on=["Indicator", "Release_Date"],
        how="left",
        validate="one_to_one"
    )

    matched["Surprise"] = (
        matched["Actual_Value"]
        - matched["Forecast_Value"]
    ).round(4)

    matched["Surprise_Unit"] = (
        unit_mapping[indicator]
    )

    surprise_frames.append(matched)

surprises = pd.concat(
    surprise_frames,
    ignore_index=True
)


# ==========================================
# 8. Classify surprises
# ==========================================

surprises["Surprise_Type"] = "Missing Data"

surprises.loc[
    surprises["Surprise"] > 0,
    "Surprise_Type"
] = "Upside Surprise"

surprises.loc[
    surprises["Surprise"] < 0,
    "Surprise_Type"
] = "Downside Surprise"

surprises.loc[
    surprises["Surprise"] == 0,
    "Surprise_Type"
] = "In Line"


# ==========================================
# 9. Cross-check unemployment actual values
# ==========================================

surprises["Actual_Mismatch_Flag"] = (
    (surprises["Indicator"] == "Unemployment")
    & surprises["Actual_Value"].notna()
    & surprises["Initial_Value"].notna()
    & (
        (
            surprises["Actual_Value"]
            - surprises["Initial_Value"]
        ).abs() > 0.05
    )
)

print("\nUnemployment Actual Value Mismatches:")

print(surprises["Actual_Mismatch_Flag"].sum())


# ==========================================
# 10. Produce forecast coverage summary
# ==========================================

coverage = (
    surprises.groupby("Indicator")
    .agg(
        Calendar_Events=("Release_Date", "count"),
        Available_Surprises=("Surprise", "count")
    )
)

coverage["Coverage_Pct"] = (
    coverage["Available_Surprises"]
    / coverage["Calendar_Events"]
    * 100
)

print("\nEconomic Surprise Coverage:")

print(coverage.round(2))


# ==========================================
# 11. Prepare market event returns
# ==========================================

market_events = windows[
    windows["Event_Type"].isin([
        "GDP", "UNRATE"
    ])
].copy()

wide = market_events.pivot(
    index=["Event_ID", "Asset"],
    columns="Event_Day",
    values="Daily_Return_Pct"
)

required_days = [0, 1, 2, 3]

if wide[required_days].isna().any().any():

    raise ValueError(
        "Incomplete event return observations."
    )

event_returns = pd.DataFrame(
    index=wide.index
)

event_returns["Event_Day_Return"] = wide[0]

event_returns["Event_To_Plus3_Return"] = (
    (
        (1 + wide[required_days] / 100)
        .prod(axis=1)
        - 1
    ) * 100
)

event_returns = event_returns.reset_index()

metadata = market_events[[
    "Event_ID",
    "Event_Type",
    "Release_Date",
    "Non_Trading_Day_Release",
    "Other_Events_In_Window"
]].drop_duplicates()

event_returns = pd.merge(
    event_returns,
    metadata,
    on="Event_ID",
    validate="many_to_one"
)


# ==========================================
# 12. Combine surprises and asset returns
# ==========================================

combined_frames = []

for indicator, event_type in event_mapping.items():

    indicator_surprises = surprises[
        surprises["Indicator"] == indicator
    ].copy()

    indicator_returns = event_returns[
        event_returns["Event_Type"] == event_type
    ].copy()

    combined = pd.merge(
        indicator_returns,
        indicator_surprises,
        on=["Event_Type", "Release_Date"],
        how="left",
        validate="many_to_one"
    )

    combined_frames.append(combined)

merged = pd.concat(
    combined_frames,
    ignore_index=True
)


# ==========================================
# 13. Define analysis samples
# ==========================================

analysis_df = merged[
    merged["Surprise"].notna()
    & (merged["Non_Trading_Day_Release"] == False)
    & (merged["Actual_Mismatch_Flag"] == False)
].copy()

reduced_sample = analysis_df[
    analysis_df["Other_Events_In_Window"] == 0
].copy()

samples = {
    "Trading-Day Releases": analysis_df,
    "Reduced Overlap": reduced_sample
}


# ==========================================
# 14. Calculate conditional market responses
# ==========================================

summary_frames = []

for sample_name, sample_df in samples.items():

    summary = (
        sample_df.groupby([
            "Indicator",
            "Surprise_Type",
            "Asset"
        ])
        .agg(
            Events=("Event_ID", "nunique"),

            Mean_Event_Day_Return=(
                "Event_Day_Return", "mean"
            ),

            Event_Day_Volatility=(
                "Event_Day_Return", "std"
            ),

            Mean_Event_To_Plus3_Return=(
                "Event_To_Plus3_Return", "mean"
            )
        )
        .reset_index()
    )

    summary["Sample"] = sample_name

    summary_frames.append(summary)

results = pd.concat(
    summary_frames,
    ignore_index=True
)


# ==========================================
# 15. Display results
# ==========================================

print("\nSample Sizes:")

for sample_name, sample_df in samples.items():

    print(f"\n{sample_name}:")

    print(
        sample_df.groupby("Indicator")
        ["Event_ID"].nunique()
    )

print("\nSurprise Category Counts:")

print(
    analysis_df[[
        "Indicator",
        "Event_ID",
        "Surprise_Type"
    ]]
    .drop_duplicates()
    .groupby(
        ["Indicator", "Surprise_Type"]
    )
    .size()
    .unstack(fill_value=0)
)

for indicator in event_mapping:

    selected = results[
        (results["Indicator"] == indicator)
        & (results["Sample"] == "Trading-Day Releases")
    ]

    table = selected.pivot(
        index="Asset",
        columns="Surprise_Type",
        values="Mean_Event_Day_Return"
    )

    print(f"\n{indicator} Surprise — Event-Day Returns:")

    print(table.round(3))


# ==========================================
# 16. Display validation examples
# ==========================================

validation_dates = pd.to_datetime([
    "2024-01-05",
    "2024-07-25"
])

print("\nValidation Examples:")

print(
    surprises.loc[
        surprises["Release_Date"]
        .isin(validation_dates),
        [
            "Release_Date",
            "Indicator",
            "Actual_Value",
            "Forecast_Value",
            "Surprise",
            "Surprise_Unit"
        ]
    ].to_string(index=False)
)


# ==========================================
# 17. Save research outputs
# ==========================================

surprises.to_csv(
    processed_dir
    / "growth_labour_surprises.csv",
    index=False
)

merged.to_csv(
    processed_dir
    / "growth_labour_event_returns.csv",
    index=False
)

results.to_csv(
    processed_dir
    / "growth_labour_event_summary.csv",
    index=False
)

print("\nGrowth and labour event studies successfully saved.")
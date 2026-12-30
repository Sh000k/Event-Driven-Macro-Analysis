import pandas as pd
from pathlib import Path


# ==========================================
# 1. Load existing datasets
# ==========================================

processed_dir = Path("data/processed")

macro_df = pd.read_csv(
    processed_dir / "point_in_time_data.csv"
)

market_df = pd.read_csv(
    processed_dir / "market_returns.csv"
)

macro_df["Date"] = pd.to_datetime(macro_df["Date"])
market_df["Date"] = pd.to_datetime(market_df["Date"])


# ==========================================
# 2. Define macroeconomic indicators
# ==========================================

indicators = {
    "CPI": "Inflation",
    "GDP": "Economic Growth",
    "UNRATE": "Labour Market"
}


# ==========================================
# 3. Extract historical release events
# ==========================================

def extract_release_events(df, indicator, category):

    columns = [
        "Date",
        f"{indicator}_Observation_Date",
        f"{indicator}_Release_Date",
        f"{indicator}_Initial_Value"
    ]

    events = df[columns].copy()

    events.columns = [
        "Date",
        "Observation_Date",
        "Release_Date",
        "Initial_Value"
    ]

    events["Observation_Date"] = pd.to_datetime(
        events["Observation_Date"]
    )

    events["Release_Date"] = pd.to_datetime(
        events["Release_Date"]
    )

    # Remove rows without a valid recorded release
    events = events.dropna(
        subset=[
            "Observation_Date",
            "Release_Date",
            "Initial_Value"
        ]
    )

    # Collapse repeated daily macro observations
    events = (
        events.groupby(
            ["Observation_Date", "Release_Date"],
            as_index=False
        )
        .agg(
            Initial_Value=("Initial_Value", "first"),
            First_Visible_Trading_Date=("Date", "min"),
            Distinct_Values=("Initial_Value", "nunique")
        )
    )

    events["Event_Type"] = indicator
    events["Category"] = category

    # Flag potentially inconsistent source records
    events["Multiple_Values_Flag"] = (
        events["Distinct_Values"] > 1
    )

    events["Multiple_Release_Dates_Flag"] = (
        events["Observation_Date"]
        .duplicated(keep=False)
    )

    return events


# ==========================================
# 4. Build combined calendar
# ==========================================

event_datasets = []

for indicator, category in indicators.items():

    events = extract_release_events(
        macro_df,
        indicator,
        category
    )

    event_datasets.append(events)

calendar = pd.concat(
    event_datasets,
    ignore_index=True
)


# ==========================================
# 5. Restrict to our research period
# ==========================================

start_date = market_df["Date"].min()
end_date = market_df["Date"].max()

calendar = calendar[
    (calendar["Release_Date"] >= start_date)
    & (calendar["Release_Date"] <= end_date)
].copy()


# ==========================================
# 6. Match releases to trading dates
# ==========================================

trading_dates = (
    market_df[["Date"]]
    .drop_duplicates()
    .sort_values("Date")
    .rename(columns={
        "Date": "Candidate_Event_Trading_Date"
    })
)

calendar = calendar.sort_values("Release_Date")

calendar = pd.merge_asof(
    calendar,
    trading_dates,
    left_on="Release_Date",
    right_on="Candidate_Event_Trading_Date",
    direction="forward"
)


# ==========================================
# 7. Calculate publication delays
# ==========================================

calendar["Release_Lag_Days"] = (
    calendar["Release_Date"]
    - calendar["Observation_Date"]
).dt.days

calendar["Visibility_Lag_Days"] = (
    calendar["First_Visible_Trading_Date"]
    - calendar["Release_Date"]
).dt.days


# ==========================================
# 8. Display diagnostics
# ==========================================

print("\nEconomic Calendar Shape:")
print(calendar.shape)

print("\nEvents by Type:")
print(calendar["Event_Type"].value_counts())

print("\nFirst Ten Events:")
print(calendar.head(10).to_string(index=False))

print("\nMost Recent CPI Events:")
print(
    calendar[
        calendar["Event_Type"] == "CPI"
    ].tail(6).to_string(index=False)
)

print("\nMultiple Values Flags:")
print(calendar["Multiple_Values_Flag"].sum())

print("\nMultiple Release Date Flags:")
print(calendar["Multiple_Release_Dates_Flag"].sum())

print("\nUnmatched Trading Dates:")
print(
    calendar["Candidate_Event_Trading_Date"]
    .isna().sum()
)


# ==========================================
# 9. Save event calendar
# ==========================================

output_path = (
    processed_dir / "economic_event_calendar.csv"
)

calendar.to_csv(output_path, index=False)

print(f"\nEconomic calendar saved to: {output_path}")
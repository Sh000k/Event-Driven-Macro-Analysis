from pathlib import Path

import numpy as np
import pandas as pd


# --------------------------------------------------
# 1. Configuration
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parents[1]
PROCESSED_DIR = BASE_DIR / "data" / "processed"

ASSETS = ["SPY", "QQQ", "TLT", "GLD", "USO", "UUP"]

RETURN_COLUMNS = [
    f"{asset}_Daily_Return" for asset in ASSETS
]

WINDOW = 3


# --------------------------------------------------
# 2. Load existing datasets
# --------------------------------------------------

market = pd.read_csv(
    PROCESSED_DIR / "market_returns.csv",
    parse_dates=["Date"]
)

calendar = pd.read_csv(
    PROCESSED_DIR / "economic_event_calendar.csv",
    parse_dates=[
        "Release_Date",
        "Candidate_Event_Trading_Date"
    ]
)

market = market.sort_values("Date").reset_index(drop=True)

assert market["Date"].is_unique
assert market["Date"].is_monotonic_increasing

trading_dates = pd.DatetimeIndex(market["Date"])

macro_dates = calendar["Candidate_Event_Trading_Date"]


# --------------------------------------------------
# 3. Historical scheduled FOMC announcement dates
# --------------------------------------------------

scheduled_dates = """
2020-01-29 2020-04-29 2020-06-10 2020-07-29
2020-09-16 2020-11-05 2020-12-16

2021-01-27 2021-03-17 2021-04-28 2021-06-16
2021-07-28 2021-09-22 2021-11-03 2021-12-15

2022-01-26 2022-03-16 2022-05-04 2022-06-15
2022-07-27 2022-09-21 2022-11-02 2022-12-14

2023-02-01 2023-03-22 2023-05-03 2023-06-14
2023-07-26 2023-09-20 2023-11-01 2023-12-13

2024-01-31 2024-03-20 2024-05-01 2024-06-12
2024-07-31 2024-09-18 2024-11-07 2024-12-18

2025-01-29 2025-03-19 2025-05-07 2025-06-18
2025-07-30 2025-09-17 2025-10-29 2025-12-10
"""

fomc = pd.DataFrame({
    "Release_Date": pd.to_datetime(scheduled_dates.split()),
    "Announcement_Type": "Scheduled Meeting"
})


# --------------------------------------------------
# 4. Additional emergency announcements
# --------------------------------------------------

emergency = pd.DataFrame({
    "Release_Date": pd.to_datetime([
        "2020-03-03",
        "2020-03-15",
        "2020-03-23"
    ]),
    "Announcement_Type": [
        "Emergency Meeting",
        "Emergency Meeting",
        "Emergency Asset Purchases"
    ]
})

fomc = pd.concat(
    [fomc, emergency],
    ignore_index=True
)

fomc = fomc.sort_values("Release_Date").reset_index(drop=True)

fomc["Event_Type"] = "FOMC"

fomc["Event_ID"] = (
    "FOMC_" +
    fomc["Release_Date"].dt.strftime("%Y-%m-%d")
)


# --------------------------------------------------
# 5. Align announcements with trading dates
# --------------------------------------------------

def get_trading_date(release_date):

    position = trading_dates.searchsorted(release_date)

    if position >= len(trading_dates):
        return pd.NaT

    return trading_dates[position]


fomc["Event_Trading_Date"] = (
    fomc["Release_Date"].apply(get_trading_date)
)

fomc["Non_Trading_Day_Release"] = (
    fomc["Release_Date"] != fomc["Event_Trading_Date"]
)

fomc["Visibility_Lag_Days"] = (
    fomc["Event_Trading_Date"] - fomc["Release_Date"]
).dt.days

assert fomc["Release_Date"].is_unique
assert fomc["Event_Trading_Date"].notna().all()
assert len(fomc) == 50


# --------------------------------------------------
# 6. Construct event windows
# --------------------------------------------------

event_records = []

for _, event in fomc.iterrows():

    event_date = event["Event_Trading_Date"]

    position = trading_dates.get_loc(event_date)

    start = position - WINDOW
    end = position + WINDOW + 1

    if start < 0 or end > len(market):
        raise ValueError("Incomplete FOMC event window.")

    window_data = market.iloc[start:end]

    start_date = window_data["Date"].min()
    end_date = window_data["Date"].max()

    macro_in_window = macro_dates.between(
        start_date, end_date
    ).sum()

    macro_on_event_day = (
        macro_dates == event_date
    ).sum()

    other_fomc = (
        fomc["Event_Trading_Date"].between(
            start_date, end_date
        )
        & (fomc["Event_ID"] != event["Event_ID"])
    ).sum()

    for _, row in window_data.iterrows():

        event_day = (
            trading_dates.get_loc(row["Date"]) - position
        )

        for asset in ASSETS:

            event_records.append({
                "Event_ID": event["Event_ID"],
                "Release_Date": event["Release_Date"],
                "Event_Trading_Date": event_date,
                "Announcement_Type": event["Announcement_Type"],
                "Non_Trading_Day_Release": (
                    event["Non_Trading_Day_Release"]
                ),
                "Other_Macro_Events_In_Window": macro_in_window,
                "Macro_Events_On_Event_Day": macro_on_event_day,
                "Other_FOMC_Events_In_Window": other_fomc,
                "Date": row["Date"],
                "Event_Day": event_day,
                "Asset": asset,
                "Daily_Return_Pct": row[f"{asset}_Daily_Return"]
            })

event_windows = pd.DataFrame(event_records)

assert event_windows["Daily_Return_Pct"].notna().all()

assert len(event_windows) == (
    len(fomc) * (2 * WINDOW + 1) * len(ASSETS)
)


# --------------------------------------------------
# 7. Calculate event returns
# --------------------------------------------------

def compound_returns(returns):

    return (
        np.prod(1 + returns / 100) - 1
    ) * 100


event_returns = []

for (event_id, asset), group in event_windows.groupby(
    ["Event_ID", "Asset"]
):

    group = group.sort_values("Event_Day")

    metadata = group.iloc[0]

    event_day_return = group.loc[
        group["Event_Day"] == 0,
        "Daily_Return_Pct"
    ].iloc[0]

    post_event = group.loc[
        group["Event_Day"] > 0,
        "Daily_Return_Pct"
    ]

    event_to_plus3 = group.loc[
        group["Event_Day"] >= 0,
        "Daily_Return_Pct"
    ]

    event_returns.append({
        "Event_ID": event_id,
        "Asset": asset,
        "Release_Date": metadata["Release_Date"],
        "Event_Trading_Date": metadata["Event_Trading_Date"],
        "Announcement_Type": metadata["Announcement_Type"],
        "Non_Trading_Day_Release": (
            metadata["Non_Trading_Day_Release"]
        ),
        "Other_Macro_Events_In_Window": (
            metadata["Other_Macro_Events_In_Window"]
        ),
        "Macro_Events_On_Event_Day": (
            metadata["Macro_Events_On_Event_Day"]
        ),
        "Other_FOMC_Events_In_Window": (
            metadata["Other_FOMC_Events_In_Window"]
        ),
        "Event_Day_Return": event_day_return,
        "Absolute_Event_Day_Return": abs(event_day_return),
        "Post_Event_Return": compound_returns(post_event),
        "Event_To_Plus3_Return": compound_returns(event_to_plus3)
    })

event_returns = pd.DataFrame(event_returns)


# --------------------------------------------------
# 8. Construct research samples
# --------------------------------------------------

scheduled = event_returns[
    (event_returns["Announcement_Type"] == "Scheduled Meeting")
    & (~event_returns["Non_Trading_Day_Release"])
].copy()

reduced_overlap = scheduled[
    (scheduled["Other_Macro_Events_In_Window"] == 0)
    & (scheduled["Other_FOMC_Events_In_Window"] == 0)
].copy()


# Exclude known announcement dates from benchmark

announcement_dates = pd.concat([
    macro_dates,
    fomc["Event_Trading_Date"]
]).dropna().unique()

benchmark = market[
    ~market["Date"].isin(announcement_dates)
]


# --------------------------------------------------
# 9. Summarise FOMC market reactions
# --------------------------------------------------

def summarise_events(data, sample_name):

    summary = data.groupby("Asset").agg(
        Events=("Event_ID", "nunique"),

        Mean_Event_Day_Return=(
            "Event_Day_Return", "mean"
        ),

        Mean_Absolute_Event_Day_Return=(
            "Absolute_Event_Day_Return", "mean"
        ),

        Positive_Event_Days_Pct=(
            "Event_Day_Return",
            lambda x: (x > 0).mean() * 100
        ),

        Mean_Event_To_Plus3_Return=(
            "Event_To_Plus3_Return", "mean"
        )
    ).reset_index()

    benchmark_returns = {
        asset: benchmark[
            f"{asset}_Daily_Return"
        ].abs().mean()

        for asset in ASSETS
    }

    summary["Mean_Absolute_Benchmark_Return"] = (
        summary["Asset"].map(benchmark_returns)
    )

    summary["Event_Movement_Ratio"] = (
        summary["Mean_Absolute_Event_Day_Return"]
        / summary["Mean_Absolute_Benchmark_Return"]
    )

    summary["Sample"] = sample_name

    return summary


summary = pd.concat([
    summarise_events(event_returns, "All FOMC Events"),
    summarise_events(scheduled, "Scheduled Meetings"),
    summarise_events(reduced_overlap, "Reduced Overlap")
], ignore_index=True)


# --------------------------------------------------
# 10. Check earlier macro events for FOMC overlap
# --------------------------------------------------

macro_overlap_records = []

for _, event in calendar.iterrows():

    event_date = event["Candidate_Event_Trading_Date"]

    if pd.isna(event_date) or event_date not in trading_dates:
        continue

    position = trading_dates.get_loc(event_date)

    start = trading_dates[max(0, position - WINDOW)]

    end = trading_dates[
        min(len(trading_dates) - 1, position + WINDOW)
    ]

    nearby_fomc = fomc["Event_Trading_Date"].between(
        start, end
    ).sum()

    same_day_fomc = (
        fomc["Event_Trading_Date"] == event_date
    ).sum()

    macro_overlap_records.append({
        "Event_Type": event["Event_Type"],
        "Release_Date": event["Release_Date"],
        "Event_Trading_Date": event_date,
        "FOMC_Events_In_Window": nearby_fomc,
        "FOMC_On_Event_Day": same_day_fomc
    })

macro_fomc_overlap = pd.DataFrame(macro_overlap_records)


# --------------------------------------------------
# 11. Diagnostics
# --------------------------------------------------

print("\nFOMC Announcements by Type:")
print(fomc["Announcement_Type"].value_counts())

print("\nFOMC Announcements by Year:")
print(fomc["Release_Date"].dt.year.value_counts().sort_index())

print("\nNon-Trading-Day Releases:")
print(
    fomc.loc[
        fomc["Non_Trading_Day_Release"],
        ["Release_Date", "Event_Trading_Date"]
    ].to_string(index=False)
)

print("\nEvent Window Shape:")
print(event_windows.shape)

print("\nEvent Returns Shape:")
print(event_returns.shape)

print("\nSample Sizes:")
print(summary.groupby("Sample")["Events"].first())

print("\nFOMC Movement Ratios:")
print(
    summary.pivot(
        index="Asset",
        columns="Sample",
        values="Event_Movement_Ratio"
    ).round(3)
)

print("\nScheduled Meetings Summary:")
print(
    summary[
        summary["Sample"] == "Scheduled Meetings"
    ].round(3).to_string(index=False)
)

print("\nPrevious Macro Events With FOMC Overlap:")
print(
    macro_fomc_overlap.assign(
        FOMC_Overlap=lambda x: x["FOMC_Events_In_Window"] > 0
    ).groupby("Event_Type")["FOMC_Overlap"].sum()
)

print("\nSame-Day Macro and FOMC Announcements:")
print(
    macro_fomc_overlap[
        macro_fomc_overlap["FOMC_On_Event_Day"] > 0
    ].to_string(index=False)
)


# --------------------------------------------------
# 12. Save datasets
# --------------------------------------------------

fomc.to_csv(
    PROCESSED_DIR / "fomc_event_calendar.csv",
    index=False
)

event_windows.to_csv(
    PROCESSED_DIR / "fomc_event_windows.csv",
    index=False
)

event_returns.to_csv(
    PROCESSED_DIR / "fomc_event_returns.csv",
    index=False
)

summary.to_csv(
    PROCESSED_DIR / "fomc_event_summary.csv",
    index=False
)

macro_fomc_overlap.to_csv(
    PROCESSED_DIR / "macro_event_fomc_overlap.csv",
    index=False
)

print("\nFOMC event analysis successfully saved.")


import pandas as pd
from pathlib import Path


# ==========================================
# 1. Load datasets
# ==========================================

processed_dir = Path("data/processed")

market_df = pd.read_csv(
    processed_dir / "market_returns.csv"
)

events = pd.read_csv(
    processed_dir / "economic_event_calendar.csv"
)

market_df["Date"] = pd.to_datetime(market_df["Date"])

date_columns = [
    "Observation_Date",
    "Release_Date",
    "Candidate_Event_Trading_Date"
]

for column in date_columns:
    events[column] = pd.to_datetime(events[column])

market_df = (
    market_df.sort_values("Date")
    .reset_index(drop=True)
)


# ==========================================
# 2. Validate market dates
# ==========================================

if market_df["Date"].duplicated().any():

    raise ValueError(
        "Duplicate dates found in market dataset."
    )


# ==========================================
# 3. Define event window
# ==========================================

window_length = 3

return_columns = [
    column for column in market_df.columns
    if column.endswith("_Daily_Return")
]

expected_window_size = (window_length * 2) + 1


# ==========================================
# 4. Assign unique event IDs
# ==========================================

events["Event_ID"] = (
    events["Event_Type"]
    + "_"
    + events["Observation_Date"].dt.strftime("%Y-%m-%d")
    + "_"
    + events["Release_Date"].dt.strftime("%Y-%m-%d")
)

if events["Event_ID"].duplicated().any():

    raise ValueError("Duplicate economic event IDs.")


# ==========================================
# 5. Identify trading-day positions
# ==========================================

date_positions = pd.Series(
    market_df.index,
    index=market_df["Date"]
)

events["Market_Position"] = (
    events["Candidate_Event_Trading_Date"]
    .map(date_positions)
)

if events["Market_Position"].isna().any():

    raise ValueError(
        "Some event dates cannot be matched."
    )


# ==========================================
# 6. Construct individual event windows
# ==========================================

event_windows = []
event_diagnostics = []

for event in events.itertuples(index=False):

    event_position = int(event.Market_Position)

    start_position = max(
        0, event_position - window_length
    )

    end_position = min(
        len(market_df) - 1,
        event_position + window_length
    )

    # Extract trading days around the event
    window_df = market_df.iloc[
        start_position:end_position + 1
    ][["Date"] + return_columns].copy()

    # Relative trading day
    window_df["Event_Day"] = (
        window_df.index - event_position
    )

    # Check for other economic announcements
    position_distance = (
        events["Market_Position"] - event_position
    ).abs()

    other_events_in_window = (
        (position_distance <= window_length).sum() - 1
    )

    overlapping_windows = (
        (position_distance <= 2 * window_length).sum() - 1
    )

    # Record event information
    event_info = {
        "Event_ID": event.Event_ID,
        "Event_Type": event.Event_Type,
        "Observation_Date": event.Observation_Date,
        "Release_Date": event.Release_Date,
        "Event_Trading_Date":
            event.Candidate_Event_Trading_Date,
        "Initial_Value": event.Initial_Value,
        "Window_Trading_Days": len(window_df),
        "Complete_Window":
            len(window_df) == expected_window_size,
        "Non_Trading_Day_Release":
            event.Release_Date
            != event.Candidate_Event_Trading_Date,
        "Other_Events_In_Window":
            other_events_in_window,
        "Overlapping_Windows":
            overlapping_windows,
        "Missing_Return_Cells":
            window_df[return_columns].isna().sum().sum()
    }

    for key, value in event_info.items():

        window_df[key] = value

    event_windows.append(window_df)
    event_diagnostics.append(event_info)


# ==========================================
# 7. Combine all individual event windows
# ==========================================

event_window_df = pd.concat(
    event_windows,
    ignore_index=True
)

diagnostics_df = pd.DataFrame(event_diagnostics)


# ==========================================
# 8. Convert to long format
# ==========================================

id_columns = diagnostics_df.columns.tolist() + [
    "Date",
    "Event_Day"
]

event_window_long = event_window_df.melt(
    id_vars=id_columns,
    value_vars=return_columns,
    var_name="Asset",
    value_name="Daily_Return_Pct"
)

event_window_long["Asset"] = (
    event_window_long["Asset"]
    .str.replace("_Daily_Return", "", regex=False)
)

event_window_long = (
    event_window_long.sort_values(
        ["Event_Trading_Date", "Event_ID",
         "Asset", "Event_Day"]
    )
    .reset_index(drop=True)
)


# ==========================================
# 9. Display diagnostics
# ==========================================

print("\nEvent Window Shape (Wide):")
print(event_window_df.shape)

print("\nEvent Window Shape (Long):")
print(event_window_long.shape)

print("\nUnique Events:")
print(event_window_long["Event_ID"].nunique())

print("\nObservations by Event Day:")
print(
    event_window_long["Event_Day"]
    .value_counts()
    .sort_index()
)

print("\nComplete Event Windows:")
print(diagnostics_df["Complete_Window"].value_counts())

print("\nNon-Trading-Day Releases:")
print(diagnostics_df["Non_Trading_Day_Release"].sum())

print("\nEvents With Other Announcements in Window:")
print(
    (diagnostics_df["Other_Events_In_Window"] > 0)
    .sum()
)

print("\nEvents With Overlapping Event Windows:")
print(
    (diagnostics_df["Overlapping_Windows"] > 0)
    .sum()
)

print("\nMissing Return Observations:")
print(
    event_window_long["Daily_Return_Pct"]
    .isna().sum()
)

print("\nExample CPI Event:")
example_id = (
    events.loc[
        events["Event_Type"] == "CPI",
        "Event_ID"
    ].iloc[0]
)

example = event_window_long[
    (event_window_long["Event_ID"] == example_id)
    & (event_window_long["Asset"] == "SPY")
]

print(
    example[[
        "Event_ID",
        "Date",
        "Event_Day",
        "Asset",
        "Daily_Return_Pct"
    ]].to_string(index=False)
)


# ==========================================
# 10. Save outputs
# ==========================================

event_window_long.to_csv(
    processed_dir / "economic_event_windows.csv",
    index=False
)

diagnostics_df.to_csv(
    processed_dir / "event_window_diagnostics.csv",
    index=False
)

print("\nEvent window datasets successfully saved.")


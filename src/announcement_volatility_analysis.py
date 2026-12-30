
from pathlib import Path

import numpy as np
import pandas as pd


# ============================================================
# 1. Configuration
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

PROCESSED = ROOT / "data" / "processed"
RAW = ROOT / "data" / "raw"

EVENT_WINDOW = 3
TRADING_DAYS = 252
FORWARD_WINDOW = 21


# ============================================================
# 2. Load market returns and point-in-time data
# ============================================================

returns = pd.read_csv(
    PROCESSED / "market_returns.csv",
    parse_dates=["Date"],
)

pit = pd.read_csv(
    PROCESSED / "point_in_time_data.csv",
    parse_dates=["Date"],
)

market = (
    returns[["Date", "SPY_Daily_Return"]]
    .sort_values("Date")
    .reset_index(drop=True)
)

assert not market["Date"].duplicated().any()

market["SPY_Daily_Return"] = pd.to_numeric(
    market["SPY_Daily_Return"],
    errors="coerce",
)


# ============================================================
# 3. Recover original contemporaneous VIX observations
# ============================================================

vix = pit[
    ["VIX_Observation_Date", "VIX_Initial_Value"]
].copy()

vix = vix.rename(columns={
    "VIX_Observation_Date": "Date",
    "VIX_Initial_Value": "VIX_Close",
})

vix["Date"] = pd.to_datetime(
    vix["Date"],
    errors="coerce",
)

vix["VIX_Close"] = pd.to_numeric(
    vix["VIX_Close"],
    errors="coerce",
)

vix = vix.dropna()

conflicts = (
    vix.groupby("Date")["VIX_Close"]
    .nunique()
    .gt(1)
    .sum()
)

if conflicts:

    raise ValueError(
        f"Conflicting VIX observations: {conflicts}"
    )

vix = vix.drop_duplicates("Date")

market = market.merge(
    vix,
    on="Date",
    how="left",
    validate="one_to_one",
)

market = market.sort_values(
    "Date"
).reset_index(drop=True)

print("Market Dataset Shape:")
print(market.shape)

print("\nMissing Contemporaneous VIX Observations:")
print(market["VIX_Close"].isna().sum())


# ============================================================
# 4. Volatility feature engineering
# ============================================================

# Never forward-fill missing contemporaneous VIX values.

market["Prior_VIX"] = (
    market["VIX_Close"].shift(1)
)

market["VIX_Event_Change_PP"] = (
    market["VIX_Close"]
    - market["Prior_VIX"]
)

market["Absolute_VIX_Change_PP"] = (
    market["VIX_Event_Change_PP"].abs()
)

market["Pre_Event_VIX_Change_PP"] = (
    market["VIX_Close"].shift(1)
    - market["VIX_Close"].shift(3)
)

market["Post_Event_1D_VIX_Change_PP"] = (
    market["VIX_Close"].shift(-1)
    - market["VIX_Close"]
)

market["Post_Event_3D_VIX_Change_PP"] = (
    market["VIX_Close"].shift(-3)
    - market["VIX_Close"]
)

market["Absolute_SPY_Return_Pct"] = (
    market["SPY_Daily_Return"].abs()
)

rolling_realised = (
    market["SPY_Daily_Return"]
    .rolling(
        FORWARD_WINDOW,
        min_periods=FORWARD_WINDOW,
    )
    .std()
    * np.sqrt(TRADING_DAYS)
)

# From the prior close, realised returns include event day
# through event day + 20 trading sessions.

market["Prior_Forward_Realised_Vol_21D"] = (
    rolling_realised.shift(-20)
)

# From the event close, use event day + 1 through + 21.

market["Event_Forward_Realised_Vol_21D"] = (
    rolling_realised.shift(-21)
)

market["Prior_Volatility_Spread_PP"] = (
    market["Prior_VIX"]
    - market["Prior_Forward_Realised_Vol_21D"]
)

market["Event_Volatility_Spread_PP"] = (
    market["VIX_Close"]
    - market["Event_Forward_Realised_Vol_21D"]
)

market["Year"] = market["Date"].dt.year

market["Weekday"] = (
    market["Date"].dt.day_of_week
)

market["Trading_Index"] = np.arange(len(market))


# ============================================================
# 5. Construct expanded economic announcement calendar
# ============================================================

economic = pd.read_csv(
    PROCESSED / "economic_event_calendar.csv",
    parse_dates=["Release_Date"],
)

economic = economic[
    ["Release_Date", "Event_Type"]
].rename(columns={
    "Event_Type": "Report",
})

policy = pd.read_csv(
    RAW / "mps.csv",
    parse_dates=["Date"],
)

policy = policy[["Date"]].rename(
    columns={"Date": "Release_Date"}
)

policy["Report"] = "Monetary Policy"

minutes = pd.read_csv(
    RAW / "mps_minutes.csv",
    parse_dates=["Date"],
)

minutes = minutes[["Date"]].rename(
    columns={"Date": "Release_Date"}
)

minutes["Report"] = "FOMC Minutes"

calendar = pd.concat(
    [economic, policy, minutes],
    ignore_index=True,
)

calendar["Release_Date"] = (
    calendar["Release_Date"].dt.normalize()
)

calendar = calendar.loc[
    calendar["Release_Date"].between(
        market["Date"].min(),
        market["Date"].max(),
    )
].copy()

calendar = (
    calendar
    .drop_duplicates(["Report", "Release_Date"])
    .sort_values(["Release_Date", "Report"])
    .reset_index(drop=True)
)

calendar["Event_ID"] = (
    calendar["Report"]
    + "_"
    + calendar["Release_Date"].dt.strftime("%Y-%m-%d")
)

print("\nExpanded Calendar:")
print(calendar["Report"].value_counts())


# ============================================================
# 6. Map announcements to trading dates
# ============================================================

positions = np.searchsorted(
    market["Date"].to_numpy(dtype="datetime64[ns]"),
    calendar["Release_Date"].to_numpy(
        dtype="datetime64[ns]"
    ),
    side="left",
)

if np.any(positions >= len(market)):

    raise ValueError(
        "An announcement could not be mapped."
    )

calendar["Trading_Index"] = positions

calendar["Event_Trading_Date"] = (
    market.iloc[positions]["Date"].to_numpy()
)

calendar["Trading_Day_Release"] = (
    calendar["Release_Date"]
    == calendar["Event_Trading_Date"]
)

calendar["Same_Day_Announcements"] = (
    calendar.groupby("Trading_Index")["Event_ID"]
    .transform("count")
)

event_indices = calendar[
    "Trading_Index"
].to_numpy()

calendar["Announcements_In_Window"] = [
    int(
        np.sum(
            np.abs(event_indices - position)
            <= EVENT_WINDOW
        )
    )
    for position in event_indices
]

calendar["No_Same_Day_Overlap"] = (
    calendar["Same_Day_Announcements"] == 1
)

calendar["Reduced_Overlap"] = (
    calendar["Announcements_In_Window"] == 1
)


# ============================================================
# 7. Identify non-announcement benchmark dates
# ============================================================

excluded = np.zeros(
    len(market),
    dtype=bool,
)

for position in event_indices:

    start = max(
        0,
        position - EVENT_WINDOW,
    )

    end = min(
        len(market),
        position + EVENT_WINDOW + 1,
    )

    excluded[start:end] = True

market["No_Tracked_Announcement_In_Window"] = (
    ~excluded
)

benchmark = market.loc[
    market["No_Tracked_Announcement_In_Window"]
    & market["VIX_Event_Change_PP"].notna()
].copy()

# Match non-announcement benchmark observations
# by calendar year and weekday.

matched_benchmarks = (
    benchmark
    .groupby(
        ["Year", "Weekday"],
        as_index=False,
    )
    .agg(
        Benchmark_Observations=(
            "VIX_Event_Change_PP",
            "count",
        ),
        Benchmark_Mean_VIX_Change_PP=(
            "VIX_Event_Change_PP",
            "mean",
        ),
        Benchmark_Mean_Absolute_VIX_Change_PP=(
            "Absolute_VIX_Change_PP",
            "mean",
        ),
    )
)


# ============================================================
# 8. Merge market context with announcements
# ============================================================

events = calendar.merge(
    market.drop(columns=["Date"]),
    on="Trading_Index",
    how="left",
    validate="many_to_one",
    indicator=True,
)

print("\nAnnouncement Merge Validation:")
print(events["_merge"].value_counts())

assert events["_merge"].eq("both").all()

events = events.drop(columns="_merge")

events = events.merge(
    matched_benchmarks,
    on=["Year", "Weekday"],
    how="left",
    validate="many_to_one",
)


# ============================================================
# 9. Define alternative research samples
# ============================================================

samples = {
    "All Trading-Day Releases": (
        events["Trading_Day_Release"]
    ),
    "Primary - No Same-Day Overlap": (
        events["Trading_Day_Release"]
        & events["No_Same_Day_Overlap"]
    ),
    "Reduced Overlap": (
        events["Trading_Day_Release"]
        & events["Reduced_Overlap"]
    ),
}


# ============================================================
# 10. Announcement volatility summary
# ============================================================

summary_records = []

for sample_name, mask in samples.items():

    for report, group in events.groupby("Report"):

        sample = group.loc[mask.loc[group.index]]

        valid = sample.dropna(
            subset=["VIX_Event_Change_PP"]
        )

        matched = valid.dropna(
            subset=[
                "Benchmark_Mean_Absolute_VIX_Change_PP"
            ]
        )

        benchmark_mean = matched[
            "Benchmark_Mean_Absolute_VIX_Change_PP"
        ].mean()

        movement_ratio = (
            matched["Absolute_VIX_Change_PP"].mean()
            / benchmark_mean
            if pd.notna(benchmark_mean)
            and benchmark_mean > 0
            else np.nan
        )

        probability_vix_rises = (
            (
                valid["VIX_Event_Change_PP"] > 0
            ).mean() * 100
            if len(valid)
            else np.nan
        )

        summary_records.append({
            "Sample": sample_name,
            "Report": report,
            "Events": len(sample),
            "Valid_VIX_Event_Changes": len(valid),
            "Matched_Benchmark_Events": len(matched),

            "Mean_Prior_VIX": (
                sample["Prior_VIX"].mean()
            ),

            "Mean_Event_VIX_Change_PP": (
                valid["VIX_Event_Change_PP"].mean()
            ),

            "Median_Event_VIX_Change_PP": (
                valid["VIX_Event_Change_PP"].median()
            ),

            "Mean_Absolute_Event_VIX_Change_PP": (
                valid["Absolute_VIX_Change_PP"].mean()
            ),

            "Probability_VIX_Rises_Pct": (
                probability_vix_rises
            ),

            "Mean_Pre_Event_VIX_Change_PP": (
                sample["Pre_Event_VIX_Change_PP"].mean()
            ),

            "Mean_Post_Event_1D_VIX_Change_PP": (
                sample[
                    "Post_Event_1D_VIX_Change_PP"
                ].mean()
            ),

            "Mean_Post_Event_3D_VIX_Change_PP": (
                sample[
                    "Post_Event_3D_VIX_Change_PP"
                ].mean()
            ),

            "Mean_Absolute_SPY_Return_Pct": (
                sample["Absolute_SPY_Return_Pct"].mean()
            ),

            "Mean_Absolute_Matched_Benchmark_Change_PP": (
                benchmark_mean
            ),

            "VIX_Movement_Ratio": movement_ratio,

            "Prior_Volatility_Spread_Observations": (
                sample[
                    "Prior_Volatility_Spread_PP"
                ].notna().sum()
            ),

            "Event_Volatility_Spread_Observations": (
                sample[
                    "Event_Volatility_Spread_PP"
                ].notna().sum()
            ),

            "Mean_Prior_Volatility_Spread_PP": (
                sample[
                    "Prior_Volatility_Spread_PP"
                ].mean()
            ),

            "Mean_Event_Volatility_Spread_PP": (
                sample[
                    "Event_Volatility_Spread_PP"
                ].mean()
            ),
        })


summary = pd.DataFrame(summary_records)


# ============================================================
# 11. Reconstruct seven-day VIX event paths
# ============================================================

path_records = []

for event in events.itertuples(index=False):

    prior_index = event.Trading_Index - 1

    prior_vix = (
        market.iloc[prior_index]["VIX_Close"]
        if prior_index >= 0
        else np.nan
    )

    for event_day in range(
        -EVENT_WINDOW,
        EVENT_WINDOW + 1,
    ):

        position = event.Trading_Index + event_day

        if not 0 <= position < len(market):

            continue

        observation = market.iloc[position]

        path_records.append({
            "Event_ID": event.Event_ID,
            "Report": event.Report,
            "Release_Date": event.Release_Date,
            "Date": observation["Date"],
            "Event_Day": event_day,
            "Trading_Day_Release": (
                event.Trading_Day_Release
            ),
            "No_Same_Day_Overlap": (
                event.No_Same_Day_Overlap
            ),
            "Reduced_Overlap": event.Reduced_Overlap,
            "VIX_Close": observation["VIX_Close"],
            "Prior_Event_VIX": prior_vix,
            "VIX_Change_From_Prior_Close_PP": (
                observation["VIX_Close"] - prior_vix
            ),
        })


event_paths = pd.DataFrame(path_records)

path_masks = {
    "All Trading-Day Releases": (
        event_paths["Trading_Day_Release"]
    ),
    "Primary - No Same-Day Overlap": (
        event_paths["Trading_Day_Release"]
        & event_paths["No_Same_Day_Overlap"]
    ),
    "Reduced Overlap": (
        event_paths["Trading_Day_Release"]
        & event_paths["Reduced_Overlap"]
    ),
}

path_summaries = []

for sample_name, mask in path_masks.items():

    selected = event_paths.loc[mask]

    grouped = (
        selected
        .groupby(
            ["Report", "Event_Day"],
            as_index=False,
        )
        .agg(
            Available_Observations=(
                "VIX_Change_From_Prior_Close_PP",
                "count",
            ),
            Mean_VIX_Change_From_Prior_Close_PP=(
                "VIX_Change_From_Prior_Close_PP",
                "mean",
            ),
            Median_VIX_Change_From_Prior_Close_PP=(
                "VIX_Change_From_Prior_Close_PP",
                "median",
            ),
        )
    )

    grouped["Sample"] = sample_name

    path_summaries.append(grouped)

path_summary = pd.concat(
    path_summaries,
    ignore_index=True,
)


# ============================================================
# 12. Validation checks
# ============================================================

baseline_paths = event_paths.loc[
    event_paths["Event_Day"] == -1,
    "VIX_Change_From_Prior_Close_PP",
].dropna()

baseline_violations = (
    baseline_paths.abs() > 1e-10
).sum()

duplicate_event_ids = events[
    "Event_ID"
].duplicated().sum()

duplicate_event_path_rows = event_paths.duplicated(
    ["Event_ID", "Event_Day"]
).sum()

release_mapping_violations = (
    events["Event_Trading_Date"]
    < events["Release_Date"]
).sum()

validation = {
    "Market_Observations": len(market),
    "Missing_Contemporaneous_VIX": int(
        market["VIX_Close"].isna().sum()
    ),
    "Total_Announcements": len(events),
    "Trading_Day_Releases": int(
        events["Trading_Day_Release"].sum()
    ),
    "Non_Trading_Day_Releases": int(
        (~events["Trading_Day_Release"]).sum()
    ),
    "Benchmark_Trading_Days": len(benchmark),
    "Event_Path_Observations": len(event_paths),
    "Summary_Observations": len(summary),
    "Duplicate_Event_IDs": int(duplicate_event_ids),
    "Duplicate_Event_Path_Rows": int(
        duplicate_event_path_rows
    ),
    "Release_Mapping_Violations": int(
        release_mapping_violations
    ),
    "Prior_Close_Baseline_Violations": int(
        baseline_violations
    ),
    "Missing_Event_VIX_Changes": int(
        events["VIX_Event_Change_PP"].isna().sum()
    ),
    "Primary_Valid_Events_Without_Matched_Benchmark": int(
        (
            samples["Primary - No Same-Day Overlap"]
            & events["VIX_Event_Change_PP"].notna()
            & events[
                "Benchmark_Mean_Absolute_VIX_Change_PP"
            ].isna()
        ).sum()
    ),
}

assert duplicate_event_ids == 0
assert duplicate_event_path_rows == 0
assert release_mapping_violations == 0
assert baseline_violations == 0


# ============================================================
# 13. Display research results
# ============================================================

print("\nAnnouncement Sample Sizes:")

print(
    summary.pivot(
        index="Report",
        columns="Sample",
        values="Events",
    ).to_string()
)

print("\nVIX Event-Day Movement Ratios:")

print(
    summary.pivot(
        index="Report",
        columns="Sample",
        values="VIX_Movement_Ratio",
    ).round(4).to_string()
)

primary = summary.loc[
    summary["Sample"] == "Primary - No Same-Day Overlap"
]

print("\nPrimary Sample - Volatility Responses:")

print(
    primary[[
        "Report",
        "Valid_VIX_Event_Changes",
        "Matched_Benchmark_Events",
        "Mean_Prior_VIX",
        "Mean_Pre_Event_VIX_Change_PP",
        "Mean_Event_VIX_Change_PP",
        "Probability_VIX_Rises_Pct",
        "Mean_Post_Event_1D_VIX_Change_PP",
        "Mean_Post_Event_3D_VIX_Change_PP",
    ]].round(4).to_string(index=False)
)

print("\nPrimary Sample - Implied and Realised Volatility:")

print(
    primary[[
        "Report",
        "Prior_Volatility_Spread_Observations",
        "Event_Volatility_Spread_Observations",
        "Mean_Prior_Volatility_Spread_PP",
        "Mean_Event_Volatility_Spread_PP",
    ]].round(4).to_string(index=False)
)

print("\nAverage VIX Announcement Paths:")

print(
    path_summary.loc[
        path_summary["Sample"]
        == "Primary - No Same-Day Overlap"
    ].pivot(
        index="Event_Day",
        columns="Report",
        values="Mean_VIX_Change_From_Prior_Close_PP",
    ).round(4).to_string()
)

print("\nFinal Announcement Volatility Validation:")

for key, value in validation.items():

    print(f"{key}: {value}")


# ============================================================
# 14. Save outputs
# ============================================================

outputs = {
    "announcement_volatility_events.csv": events,
    "announcement_volatility_summary.csv": summary,
    "announcement_volatility_paths.csv": event_paths,
    "announcement_volatility_path_summary.csv": path_summary,
    "announcement_volatility_benchmarks.csv": (
        matched_benchmarks
    ),
    "announcement_volatility_validation.csv": (
        pd.DataFrame([validation])
    ),
}

for filename, dataset in outputs.items():

    dataset.to_csv(
        PROCESSED / filename,
        index=False,
    )

print(f"\nDatasets Saved: {len(outputs)}")

print(
    "\nHistorical announcement volatility "
    "analysis successfully completed."
)

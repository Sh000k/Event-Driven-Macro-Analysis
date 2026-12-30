import pandas as pd
from pathlib import Path


# ==========================================
# 1. Load datasets
# ==========================================

processed_dir = Path("data/processed")

windows = pd.read_csv(
    processed_dir / "economic_event_windows.csv"
)

market_df = pd.read_csv(
    processed_dir / "market_returns.csv"
)

market_df["Date"] = pd.to_datetime(market_df["Date"])

windows["Event_Trading_Date"] = pd.to_datetime(
    windows["Event_Trading_Date"]
)


# ==========================================
# 2. Extract CPI events
# ==========================================

cpi = windows[
    windows["Event_Type"] == "CPI"
].copy()

print("\nTotal CPI Events:")
print(cpi["Event_ID"].nunique())


# ==========================================
# 3. Restructure individual event returns
# ==========================================

wide = cpi.pivot(
    index=["Event_ID", "Asset"],
    columns="Event_Day",
    values="Daily_Return_Pct"
)

wide = wide.reindex(columns=range(-3, 4))

if wide.isna().any().any():

    raise ValueError(
        "Incomplete CPI event windows detected."
    )


# ==========================================
# 4. Calculate compounded window returns
# ==========================================

def compound_returns(returns):

    return (
        (1 + returns / 100).prod(axis=1) - 1
    ) * 100


event_returns = pd.DataFrame(index=wide.index)

event_returns["Pre_Event_Return"] = compound_returns(
    wide[[-3, -2, -1]]
)

event_returns["Event_Day_Return"] = wide[0]

event_returns["Absolute_Event_Day_Return"] = (
    wide[0].abs()
)

event_returns["Post_Event_Return"] = compound_returns(
    wide[[1, 2, 3]]
)

event_returns["Event_To_Plus3_Return"] = compound_returns(
    wide[[0, 1, 2, 3]]
)

event_returns["Full_Window_Return"] = compound_returns(
    wide[[-3, -2, -1, 0, 1, 2, 3]]
)

event_returns = event_returns.reset_index()


# ==========================================
# 5. Add event information
# ==========================================

metadata_columns = [
    "Event_ID",
    "Release_Date",
    "Event_Trading_Date",
    "Other_Events_In_Window",
    "Overlapping_Windows",
    "Non_Trading_Day_Release"
]

metadata = cpi[metadata_columns].drop_duplicates()

event_returns = pd.merge(
    event_returns,
    metadata,
    on="Event_ID",
    validate="many_to_one"
)


# ==========================================
# 6. Construct reduced-overlap sample
# ==========================================

reduced_sample = event_returns[
    (event_returns["Other_Events_In_Window"] == 0)
    & (event_returns["Non_Trading_Day_Release"] == False)
].copy()

samples = {
    "All CPI Events": event_returns,
    "Reduced Overlap": reduced_sample
}


# ==========================================
# 7. Calculate descriptive statistics
# ==========================================

def summarise_cpi_events(df, sample_name):

    summary = (
        df.groupby("Asset")
        .agg(
            Events=("Event_ID", "nunique"),

            Mean_Pre_Event_Return=(
                "Pre_Event_Return", "mean"
            ),

            Mean_Event_Day_Return=(
                "Event_Day_Return", "mean"
            ),

            Median_Event_Day_Return=(
                "Event_Day_Return", "median"
            ),

            Event_Day_Volatility=(
                "Event_Day_Return", "std"
            ),

            Mean_Absolute_Event_Day_Return=(
                "Absolute_Event_Day_Return", "mean"
            ),

            Positive_Event_Days_Pct=(
                "Event_Day_Return",
                lambda x: (x > 0).mean() * 100
            ),

            Mean_Post_Event_Return=(
                "Post_Event_Return", "mean"
            ),

            Mean_Event_To_Plus3_Return=(
                "Event_To_Plus3_Return", "mean"
            ),

            Mean_Full_Window_Return=(
                "Full_Window_Return", "mean"
            )
        )
        .reset_index()
    )

    summary["Sample"] = sample_name

    return summary


summary_frames = []

for sample_name, sample_df in samples.items():

    summary = summarise_cpi_events(
        sample_df,
        sample_name
    )

    summary_frames.append(summary)

cpi_summary = pd.concat(
    summary_frames,
    ignore_index=True
)


# ==========================================
# 8. Construct non-event-day benchmark
# ==========================================

recorded_event_dates = windows[
    "Event_Trading_Date"
].unique()

return_columns = [
    column for column in market_df.columns
    if column.endswith("_Daily_Return")
]

benchmark_df = market_df[
    ~market_df["Date"].isin(recorded_event_dates)
].copy()

benchmark_long = benchmark_df.melt(
    id_vars=["Date"],
    value_vars=return_columns,
    var_name="Asset",
    value_name="Daily_Return"
)

benchmark_long["Asset"] = (
    benchmark_long["Asset"]
    .str.replace("_Daily_Return", "", regex=False)
)

benchmark_long = benchmark_long.dropna(
    subset=["Daily_Return"]
)

benchmark_long["Absolute_Return"] = (
    benchmark_long["Daily_Return"].abs()
)

benchmark_summary = (
    benchmark_long.groupby("Asset")
    .agg(
        Benchmark_Days=("Daily_Return", "count"),

        Mean_Absolute_Benchmark_Return=(
            "Absolute_Return", "mean"
        ),

        Benchmark_Daily_Volatility=(
            "Daily_Return", "std"
        )
    )
    .reset_index()
)

cpi_summary = pd.merge(
    cpi_summary,
    benchmark_summary,
    on="Asset",
    validate="many_to_one"
)

cpi_summary["Event_Movement_Ratio"] = (
    cpi_summary["Mean_Absolute_Event_Day_Return"]
    / cpi_summary["Mean_Absolute_Benchmark_Return"]
)


# ==========================================
# 9. Calculate cumulative event paths
# ==========================================

cpi = cpi.sort_values(
    ["Event_ID", "Asset", "Event_Day"]
).copy()

cpi["Growth_Factor"] = (
    1 + cpi["Daily_Return_Pct"] / 100
)

cpi["Cumulative_Return_Pct"] = (
    cpi.groupby(["Event_ID", "Asset"])
    ["Growth_Factor"]
    .cumprod()
    .sub(1)
    * 100
)

path_frames = []

for sample_name, sample_df in samples.items():

    sample_ids = sample_df["Event_ID"].unique()

    sample_path = cpi[
        cpi["Event_ID"].isin(sample_ids)
    ]

    average_path = (
        sample_path.groupby(["Asset", "Event_Day"])
        ["Cumulative_Return_Pct"]
        .mean()
        .reset_index()
    )

    average_path["Sample"] = sample_name

    path_frames.append(average_path)

cpi_paths = pd.concat(
    path_frames,
    ignore_index=True
)


# ==========================================
# 10. Display results
# ==========================================

print("\nCPI Sample Sizes:")

for sample_name, sample_df in samples.items():

    print(
        sample_name,
        sample_df["Event_ID"].nunique()
    )

display_columns = [
    "Asset",
    "Events",
    "Mean_Event_Day_Return",
    "Mean_Absolute_Event_Day_Return",
    "Mean_Absolute_Benchmark_Return",
    "Event_Movement_Ratio",
    "Positive_Event_Days_Pct",
    "Mean_Post_Event_Return",
    "Mean_Event_To_Plus3_Return"
]

for sample_name in samples:

    print(f"\n{sample_name}:")

    sample_summary = cpi_summary[
        cpi_summary["Sample"] == sample_name
    ]

    print(
        sample_summary[display_columns]
        .round(3)
        .to_string(index=False)
    )

print("\nAverage Cumulative Returns — Full Sample:")

path_table = cpi_paths[
    cpi_paths["Sample"] == "All CPI Events"
].pivot(
    index="Event_Day",
    columns="Asset",
    values="Cumulative_Return_Pct"
)

print(path_table.round(3))


# ==========================================
# 11. Save outputs
# ==========================================

event_returns.to_csv(
    processed_dir / "cpi_event_returns.csv",
    index=False
)

cpi_summary.to_csv(
    processed_dir / "cpi_event_study_summary.csv",
    index=False
)

cpi_paths.to_csv(
    processed_dir / "cpi_event_paths.csv",
    index=False
)

print("\nCPI event study datasets successfully saved.")
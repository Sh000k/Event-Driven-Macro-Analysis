import pandas as pd
from pathlib import Path


# ==========================================
# 1. Load existing datasets
# ==========================================

processed_dir = Path("data/processed")

returns = pd.read_csv(
    processed_dir / "cpi_event_returns.csv"
)

surprises = pd.read_csv(
    processed_dir / "cpi_surprises_repaired.csv"
)

returns["Release_Date"] = pd.to_datetime(
    returns["Release_Date"]
)

returns["Event_Trading_Date"] = pd.to_datetime(
    returns["Event_Trading_Date"]
)

surprises["Release_Date"] = pd.to_datetime(
    surprises["Release_Date"]
)

surprises["Candidate_Event_Trading_Date"] = (
    pd.to_datetime(
        surprises["Candidate_Event_Trading_Date"]
    )
)


# ==========================================
# 2. Merge surprise and event return data
# ==========================================

surprise_columns = [
    "Release_Date",
    "Candidate_Event_Trading_Date",
    "Headline_Actual_Pct",
    "Headline_Forecast_Pct",
    "Headline_Surprise_PP",
    "Headline_Surprise_Type",
    "Core_Actual_Pct",
    "Core_Forecast_Pct",
    "Core_Surprise_PP",
    "Core_Surprise_Type"
]

merged = pd.merge(
    returns,
    surprises[surprise_columns],
    on="Release_Date",
    how="left",
    validate="many_to_one",
    indicator=True
)

print("\nMerge Validation:")
print(merged["_merge"].value_counts())

if not merged["_merge"].eq("both").all():

    raise ValueError(
        "Some CPI records could not be matched."
    )

if not merged["Event_Trading_Date"].eq(
    merged["Candidate_Event_Trading_Date"]
).all():

    raise ValueError("Event trading dates do not match.")

merged = merged.drop(columns="_merge")

if merged.duplicated(
    subset=["Event_ID", "Asset"]
).any():

    raise ValueError(
        "Duplicate asset-event records found."
    )


# ==========================================
# 3. Select events with both surprises
# ==========================================

analysis_df = merged.dropna(
    subset=[
        "Headline_Surprise_PP",
        "Core_Surprise_PP"
    ]
).copy()

trading_day_sample = analysis_df[
    analysis_df["Non_Trading_Day_Release"] == False
].copy()

reduced_sample = trading_day_sample[
    trading_day_sample["Other_Events_In_Window"] == 0
].copy()

samples = {
    "All Matched Events": analysis_df,
    "Trading-Day Releases": trading_day_sample,
    "Reduced Overlap": reduced_sample
}


# ==========================================
# 4. Examine joint CPI surprise categories
# ==========================================

unique_events = analysis_df[[
    "Event_ID",
    "Headline_Surprise_Type",
    "Core_Surprise_Type"
]].drop_duplicates()

joint_surprise_table = pd.crosstab(
    unique_events["Headline_Surprise_Type"],
    unique_events["Core_Surprise_Type"]
)

surprise_order = [
    "Downside Surprise",
    "In Line",
    "Upside Surprise"
]

joint_surprise_table = joint_surprise_table.reindex(
    index=surprise_order,
    columns=surprise_order,
    fill_value=0
)


# ==========================================
# 5. Calculate conditional asset statistics
# ==========================================

def analyse_surprises(df, measure, sample_name):

    surprise_type = f"{measure}_Surprise_Type"

    surprise_value = f"{measure}_Surprise_PP"

    summary = (
        df.groupby([surprise_type, "Asset"])
        .agg(
            Events=("Event_ID", "nunique"),

            Mean_Surprise_PP=(
                surprise_value, "mean"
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

            Mean_Absolute_Event_Return=(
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
            )
        )
        .reset_index()
    )

    summary = summary.rename(
        columns={
            surprise_type: "Surprise_Type"
        }
    )

    summary["Indicator"] = measure

    summary["Sample"] = sample_name

    return summary


# ==========================================
# 6. Analyse both inflation measures
# ==========================================

summary_frames = []

for sample_name, sample_df in samples.items():

    for measure in ["Headline", "Core"]:

        summary = analyse_surprises(
            sample_df,
            measure,
            sample_name
        )

        summary_frames.append(summary)

surprise_summary = pd.concat(
    summary_frames,
    ignore_index=True
)


# ==========================================
# 7. Compare upside and downside reactions
# ==========================================

spread_table = surprise_summary.pivot(
    index=["Sample", "Indicator", "Asset"],
    columns="Surprise_Type",
    values="Mean_Event_Day_Return"
)

spread_table = spread_table.reindex(
    columns=surprise_order
)

spread_table["Upside_Minus_Downside_PP"] = (
    spread_table["Upside Surprise"]
    - spread_table["Downside Surprise"]
)

spread_table = spread_table.reset_index()


# ==========================================
# 8. Display sample sizes
# ==========================================

print("\nMerged Dataset Shape:")
print(merged.shape)

print("\nSample Sizes:")

for sample_name, sample_df in samples.items():

    print(
        sample_name,
        sample_df["Event_ID"].nunique()
    )

print("\nJoint Headline and Core CPI Surprises:")
print(joint_surprise_table)


# ==========================================
# 9. Display conditional event-day returns
# ==========================================

for sample_name in samples:

    for measure in ["Headline", "Core"]:

        selected = surprise_summary[
            (surprise_summary["Sample"] == sample_name)
            & (surprise_summary["Indicator"] == measure)
        ]

        return_table = selected.pivot(
            index="Asset",
            columns="Surprise_Type",
            values="Mean_Event_Day_Return"
        ).reindex(columns=surprise_order)

        print(
            f"\n{measure} CPI — {sample_name}:"
        )

        print(return_table.round(3))


# ==========================================
# 10. Display post-announcement reactions
# ==========================================

for measure in ["Headline", "Core"]:

    selected = surprise_summary[
        (surprise_summary["Sample"]
         == "Trading-Day Releases")
        & (surprise_summary["Indicator"] == measure)
    ]

    post_event_table = selected.pivot(
        index="Asset",
        columns="Surprise_Type",
        values="Mean_Event_To_Plus3_Return"
    ).reindex(columns=surprise_order)

    print(
        f"\n{measure} CPI — Event Day to T+3:"
    )

    print(post_event_table.round(3))


# ==========================================
# 11. Save research outputs
# ==========================================

merged.to_csv(
    processed_dir / "cpi_surprise_event_returns.csv",
    index=False
)

surprise_summary.to_csv(
    processed_dir / "cpi_surprise_event_summary.csv",
    index=False
)

spread_table.to_csv(
    processed_dir / "cpi_surprise_spreads.csv",
    index=False
)

joint_surprise_table.to_csv(
    processed_dir / "cpi_joint_surprise_counts.csv"
)

print("\nCPI surprise event study successfully saved.")
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm


# --------------------------------------------------
# 1. Configuration
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parents[1]

RAW_DIR = BASE_DIR / "data" / "raw"
PROCESSED_DIR = BASE_DIR / "data" / "processed"

START_DATE = "2020-01-01"
END_DATE = "2025-12-31"

NEUTRAL_THRESHOLD_BPS = 1

SURPRISE_COLUMNS = [
    "Statement_Surprise_BPS",
    "Press_Conference_Surprise_BPS",
    "Monetary_Event_Surprise_BPS"
]

ME = "Monetary_Event_Surprise_BPS"
STMT = "Statement_Surprise_BPS"
PC = "Press_Conference_Surprise_BPS"


# --------------------------------------------------
# 2. Load datasets
# --------------------------------------------------

surprises = pd.read_csv(
    RAW_DIR / "mps.csv",
    parse_dates=["Date"]
)

calendar = pd.read_csv(
    PROCESSED_DIR / "fomc_event_calendar.csv",
    parse_dates=["Release_Date", "Event_Trading_Date"]
)

returns = pd.read_csv(
    PROCESSED_DIR / "fomc_event_returns.csv",
    parse_dates=["Release_Date", "Event_Trading_Date"]
)


# --------------------------------------------------
# 3. Prepare monetary policy surprises
# --------------------------------------------------

surprises = surprises[
    surprises["Date"].between(START_DATE, END_DATE)
].copy()

assert surprises["Date"].is_unique
assert calendar["Release_Date"].is_unique

for column in ["STMT", "PC", "ME"]:

    surprises[column] = pd.to_numeric(
        surprises[column],
        errors="raise"
    )

surprises[STMT] = surprises["STMT"] * 100
surprises[PC] = surprises["PC"] * 100
surprises[ME] = surprises["ME"] * 100

surprises = surprises.rename(
    columns={"Date": "Release_Date"}
)

print("\nSource Observations in Research Period:")
print(len(surprises))


# --------------------------------------------------
# 4. Align surprises with FOMC announcements
# --------------------------------------------------

event_data = calendar.merge(
    surprises,
    on="Release_Date",
    how="left",
    validate="one_to_one",
    indicator=True
)

print("\nCalendar Merge Validation:")
print(event_data["_merge"].value_counts())

print("\nUnmatched FOMC Announcements:")
print(
    event_data.loc[
        event_data["_merge"] == "left_only",
        ["Release_Date", "Announcement_Type"]
    ].to_string(index=False)
)

print("\nSource Dates Outside Our FOMC Calendar:")
print(
    surprises.loc[
        ~surprises["Release_Date"].isin(
            calendar["Release_Date"]
        ),
        "Release_Date"
    ].to_string(index=False)
)

event_data = event_data.drop(columns="_merge")

assert len(event_data) == len(calendar)


# --------------------------------------------------
# 5. Classify monetary policy surprises
# --------------------------------------------------

def classify_surprise(values):

    return np.select(
        [
            values.isna(),
            values > NEUTRAL_THRESHOLD_BPS,
            values < -NEUTRAL_THRESHOLD_BPS
        ],
        [
            "Missing Data",
            "Hawkish",
            "Dovish"
        ],
        default="Neutral"
    )


event_data["Monetary_Surprise_Type"] = (
    classify_surprise(event_data[ME])
)

event_data["Statement_Surprise_Type"] = (
    classify_surprise(event_data[STMT])
)

event_data["Press_Conference_Surprise_Type"] = (
    classify_surprise(event_data[PC])
)

print("\nSurprise Coverage by Announcement Type:")

print(
    event_data.groupby("Announcement_Type").agg(
        Calendar_Events=("Event_ID", "size"),
        Statement_Coverage=(STMT, "count"),
        Press_Conference_Coverage=(PC, "count"),
        Monetary_Event_Coverage=(ME, "count")
    ).to_string()
)


# --------------------------------------------------
# 6. Merge surprises with asset returns
# --------------------------------------------------

assert not returns.duplicated(
    subset=["Event_ID", "Asset"]
).any()

merged = returns.merge(
    event_data[
        ["Event_ID", "Release_Date"]
        + SURPRISE_COLUMNS
        + [
            "Monetary_Surprise_Type",
            "Statement_Surprise_Type",
            "Press_Conference_Surprise_Type"
        ]
    ],
    on=["Event_ID", "Release_Date"],
    how="left",
    validate="many_to_one"
)

assert len(merged) == len(returns)

print("\nMerged Dataset Shape:")
print(merged.shape)


# --------------------------------------------------
# 7. Construct research samples
# --------------------------------------------------

scheduled = merged[
    (merged["Announcement_Type"] == "Scheduled Meeting")
    & (~merged["Non_Trading_Day_Release"])
].copy()

no_same_day_macro = scheduled[
    scheduled["Macro_Events_On_Event_Day"] == 0
].copy()

reduced_overlap = scheduled[
    (scheduled["Other_Macro_Events_In_Window"] == 0)
    & (scheduled["Other_FOMC_Events_In_Window"] == 0)
].copy()

common_windows = scheduled.dropna(
    subset=SURPRISE_COLUMNS
).copy()

samples = {
    "Scheduled Meetings": scheduled,
    "No Same-Day Macro": no_same_day_macro,
    "Reduced Overlap": reduced_overlap
}

print("\nMonetary Event Surprise Sample Sizes:")

for sample_name, sample in samples.items():

    valid = sample.dropna(subset=[ME])

    print(
        sample_name,
        valid["Event_ID"].nunique()
    )


# --------------------------------------------------
# 8. Surprise distribution and correlations
# --------------------------------------------------

scheduled_events = scheduled.drop_duplicates(
    subset="Event_ID"
)

print("\nMonetary Surprise Distribution:")
print(
    scheduled_events["Monetary_Surprise_Type"]
    .value_counts()
)

common_events = common_windows.drop_duplicates(
    subset="Event_ID"
)

print("\nCommon Statement and Press Conference Sample:")
print(len(common_events))

print("\nSurprise Summary Statistics (Basis Points):")
print(
    scheduled_events[SURPRISE_COLUMNS]
    .describe().round(3)
)

print("\nSurprise Correlation Matrix:")
print(
    common_events[SURPRISE_COLUMNS]
    .corr().round(3)
)

print("\nOpposite Material Statement and Press Conference Surprises:")

opposite_surprises = common_events[
    (
        (common_events[STMT] > NEUTRAL_THRESHOLD_BPS)
        & (common_events[PC] < -NEUTRAL_THRESHOLD_BPS)
    )
    |
    (
        (common_events[STMT] < -NEUTRAL_THRESHOLD_BPS)
        & (common_events[PC] > NEUTRAL_THRESHOLD_BPS)
    )
]

print(
    opposite_surprises[
        ["Release_Date", STMT, PC, ME]
    ].round(3).to_string(index=False)
)


# --------------------------------------------------
# 9. Descriptive event study
# --------------------------------------------------

summary_records = []

for sample_name, sample in samples.items():

    valid = sample.dropna(subset=[ME])

    summary = valid.groupby(
        ["Asset", "Monetary_Surprise_Type"]
    ).agg(
        Events=("Event_ID", "nunique"),

        Mean_Surprise_BPS=(ME, "mean"),

        Mean_Event_Day_Return=(
            "Event_Day_Return", "mean"
        ),

        Mean_Absolute_Event_Day_Return=(
            "Absolute_Event_Day_Return", "mean"
        ),

        Mean_Event_To_Plus3_Return=(
            "Event_To_Plus3_Return", "mean"
        ),

        Positive_Event_Days_Pct=(
            "Event_Day_Return",
            lambda x: (x > 0).mean() * 100
        )
    ).reset_index()

    summary["Sample"] = sample_name

    summary_records.append(summary)

summary = pd.concat(
    summary_records,
    ignore_index=True
)


# --------------------------------------------------
# 10. Continuous monetary policy sensitivity
# --------------------------------------------------

regression_records = []

HORIZONS = {
    "Event Day": "Event_Day_Return",
    "Event to T+3": "Event_To_Plus3_Return"
}


def estimate_sensitivity(
    data,
    sample_name,
    model_name,
    predictors
):

    for asset, group in data.groupby("Asset"):

        for horizon, return_column in HORIZONS.items():

            model_data = group[
                predictors + [return_column]
            ].dropna()

            if len(model_data) < 8:
                continue

            # Scale coefficients to a 10 bps surprise

            X = model_data[predictors] / 10

            X = sm.add_constant(
                X,
                has_constant="add"
            )

            y = model_data[return_column]

            if np.linalg.matrix_rank(X) < X.shape[1]:
                continue

            model = sm.OLS(y, X).fit(
                cov_type="HC3",
                use_t=True
            )

            confidence_interval = model.conf_int()

            for predictor in predictors:

                regression_records.append({
                    "Sample": sample_name,
                    "Asset": asset,
                    "Horizon": horizon,
                    "Model": model_name,
                    "Predictor": predictor,
                    "Observations": int(model.nobs),

                    "Coefficient_Per_10BPS": (
                        model.params[predictor]
                    ),

                    "Robust_Standard_Error": (
                        model.bse[predictor]
                    ),

                    "P_Value": (
                        model.pvalues[predictor]
                    ),

                    "CI_Lower_95": (
                        confidence_interval.loc[predictor, 0]
                    ),

                    "CI_Upper_95": (
                        confidence_interval.loc[predictor, 1]
                    ),

                    "R_Squared": model.rsquared,

                    "Adjusted_R_Squared": (
                        model.rsquared_adj
                    )
                })


# Combined monetary surprise across research samples

for sample_name, sample in samples.items():

    estimate_sensitivity(
        sample,
        sample_name,
        "Combined Monetary Event",
        [ME]
    )


# Compare statement and press conference measures
# using identical events

estimate_sensitivity(
    common_windows,
    "Common Windows",
    "Statement Only",
    [STMT]
)

estimate_sensitivity(
    common_windows,
    "Common Windows",
    "Press Conference Only",
    [PC]
)

estimate_sensitivity(
    common_windows,
    "Common Windows",
    "Combined Monetary Event",
    [ME]
)

estimate_sensitivity(
    common_windows,
    "Common Windows",
    "Joint Statement and Press Conference",
    [STMT, PC]
)

regressions = pd.DataFrame(regression_records)


# --------------------------------------------------
# 11. Diagnostics and results
# --------------------------------------------------

for sample_name in samples:

    print(f"\n{sample_name} — Event-Day Returns:")

    sample_summary = summary[
        summary["Sample"] == sample_name
    ]

    print(
        sample_summary.pivot(
            index="Asset",
            columns="Monetary_Surprise_Type",
            values="Mean_Event_Day_Return"
        ).round(3)
    )


print("\nScheduled Meetings — Event to T+3 Returns:")

print(
    summary[
        summary["Sample"] == "Scheduled Meetings"
    ].pivot(
        index="Asset",
        columns="Monetary_Surprise_Type",
        values="Mean_Event_To_Plus3_Return"
    ).round(3)
)


print("\nCombined Monetary Surprise Sensitivities:")

combined = regressions[
    (regressions["Model"] == "Combined Monetary Event")
    & (regressions["Sample"] != "Common Windows")
    & (regressions["Horizon"] == "Event Day")
]

print(
    combined.pivot(
        index="Asset",
        columns="Sample",
        values="Coefficient_Per_10BPS"
    ).round(3)
)


print("\nStatement and Press Conference Comparison:")

comparison = regressions[
    (regressions["Sample"] == "Common Windows")
    & (regressions["Horizon"] == "Event Day")
].copy()

comparison["Estimate"] = (
    comparison["Model"]
    + " - "
    + comparison["Predictor"]
      .str.replace("_Surprise_BPS", "", regex=False)
)

print(
    comparison.pivot(
        index="Asset",
        columns="Estimate",
        values="Coefficient_Per_10BPS"
    ).round(3)
)


print("\nPrimary Sample Regression Results:")

print(
    regressions[
        regressions["Sample"] == "Scheduled Meetings"
    ][[
        "Asset",
        "Horizon",
        "Observations",
        "Coefficient_Per_10BPS",
        "Robust_Standard_Error",
        "P_Value",
        "CI_Lower_95",
        "CI_Upper_95",
        "R_Squared"
    ]].round(4).to_string(index=False)
)


# --------------------------------------------------
# 12. Save datasets
# --------------------------------------------------

event_data.to_csv(
    PROCESSED_DIR / "monetary_policy_surprises.csv",
    index=False
)

merged.to_csv(
    PROCESSED_DIR / "monetary_policy_event_returns.csv",
    index=False
)

summary.to_csv(
    PROCESSED_DIR / "monetary_policy_event_summary.csv",
    index=False
)

regressions.to_csv(
    PROCESSED_DIR / "monetary_policy_sensitivities.csv",
    index=False
)

print("\nMonetary policy surprise analysis successfully saved.")


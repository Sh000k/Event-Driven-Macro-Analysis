from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm

from statsmodels.stats.multitest import multipletests


# --------------------------------------------------
# 1. Configuration
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parents[1]

RAW_DIR = BASE_DIR / "data" / "raw"
PROCESSED_DIR = BASE_DIR / "data" / "processed"

ASSETS = ["SPY", "QQQ", "TLT", "GLD", "USO", "UUP"]

MIN_OBSERVATIONS = 8
ALPHA = 0.05


# --------------------------------------------------
# 2. Load existing datasets
# --------------------------------------------------

market = pd.read_csv(
    PROCESSED_DIR / "market_returns.csv",
    parse_dates=["Date"]
).sort_values("Date").reset_index(drop=True)

macro_calendar = pd.read_csv(
    PROCESSED_DIR / "economic_event_calendar.csv",
    parse_dates=["Release_Date"]
)

fomc_calendar = pd.read_csv(
    PROCESSED_DIR / "fomc_event_calendar.csv",
    parse_dates=["Release_Date"]
)

cpi = pd.read_csv(
    PROCESSED_DIR / "cpi_surprises_repaired.csv",
    parse_dates=["Release_Date"]
)

growth = pd.read_csv(
    PROCESSED_DIR / "growth_labour_surprises.csv",
    parse_dates=["Release_Date"]
)

policy = pd.read_csv(
    PROCESSED_DIR / "monetary_policy_surprises.csv",
    parse_dates=["Release_Date"]
)

policy_source = pd.read_csv(
    RAW_DIR / "mps.csv",
    parse_dates=["Date"]
)

minutes_source = pd.read_csv(
    RAW_DIR / "mps_minutes.csv",
    parse_dates=["Date"]
)

assert market["Date"].is_unique

trading_dates = pd.DatetimeIndex(market["Date"])

start_date = trading_dates.min()
end_date = trading_dates.max()


# --------------------------------------------------
# 3. Expand the announcement overlap calendar
# --------------------------------------------------

source_events = policy_source[
    policy_source["Date"].between(start_date, end_date)
][["Date"]].rename(
    columns={"Date": "Release_Date"}
)

source_events["Event_Type"] = "FOMC"

extra_policy_events = source_events[
    ~source_events["Release_Date"].isin(
        fomc_calendar["Release_Date"]
    )
]

minutes_events = minutes_source[
    minutes_source["Date"].between(start_date, end_date)
][["Date"]].rename(
    columns={"Date": "Release_Date"}
)

minutes_events["Event_Type"] = "FOMC_MINUTES"

calendar = pd.concat([
    macro_calendar[["Event_Type", "Release_Date"]],
    fomc_calendar[["Event_Type", "Release_Date"]],
    extra_policy_events,
    minutes_events
], ignore_index=True)

calendar = (
    calendar.drop_duplicates(
        subset=["Event_Type", "Release_Date"]
    )
    .sort_values("Release_Date")
    .reset_index(drop=True)
)

calendar["Trading_Index"] = trading_dates.searchsorted(
    calendar["Release_Date"]
)

assert (calendar["Trading_Index"] < len(trading_dates)).all()

calendar["Event_Trading_Date"] = trading_dates.take(
    calendar["Trading_Index"]
)

calendar["Trading_Day_Release"] = (
    calendar["Release_Date"]
    == calendar["Event_Trading_Date"]
)

positions = calendar["Trading_Index"].to_numpy()

calendar["Other_Events_Same_Day"] = [
    int(np.sum(positions == position) - 1)
    for position in positions
]

calendar["Other_Events_Plus_Minus3"] = [
    int(np.sum(np.abs(positions - position) <= 3) - 1)
    for position in positions
]

print("\nAdditional Policy Communication Dates:")
print(extra_policy_events.to_string(index=False))

print("\nExpanded Calendar by Event Type:")
print(calendar["Event_Type"].value_counts())


# --------------------------------------------------
# 4. Standardise economic surprise measures
# --------------------------------------------------

def prepare_signal(
    data,
    surprise_column,
    indicator,
    event_type,
    scale,
    unit
):

    result = data[
        ["Release_Date", surprise_column]
    ].copy()

    result = result.rename(
        columns={surprise_column: "Surprise"}
    )

    result["Indicator"] = indicator
    result["Event_Type"] = event_type
    result["Surprise_Scale"] = scale
    result["Reporting_Unit"] = unit

    return result


signals = [
    prepare_signal(
        cpi, "Headline_Surprise_PP",
        "Headline CPI", "CPI",
        0.1, "0.1 percentage point"
    ),

    prepare_signal(
        cpi, "Core_Surprise_PP",
        "Core CPI", "CPI",
        0.1, "0.1 percentage point"
    )
]


# Remove previously identified unemployment mismatches

mismatch = (
    growth["Actual_Mismatch_Flag"]
    .astype(str)
    .str.lower()
    .isin(["true", "1", "1.0"])
)

growth = growth[~mismatch].copy()

growth_configuration = [
    ("GDP", "GDP", 1, "1 percentage point"),
    ("Unemployment", "UNRATE", 0.1, "0.1 percentage point"),
    ("NFP", "UNRATE", 100, "100,000 jobs"),
    ("AHE", "UNRATE", 0.1, "0.1 percentage point")
]

for indicator, event_type, scale, unit in growth_configuration:

    signals.append(
        prepare_signal(
            growth[growth["Indicator"] == indicator],
            "Surprise",
            indicator,
            event_type,
            scale,
            unit
        )
    )


scheduled_policy = policy[
    policy["Announcement_Type"] == "Scheduled Meeting"
]

signals.append(
    prepare_signal(
        scheduled_policy,
        "Monetary_Event_Surprise_BPS",
        "Monetary Policy",
        "FOMC",
        10,
        "10 basis points"
    )
)

signals = pd.concat(signals, ignore_index=True)

signals["Surprise"] = pd.to_numeric(
    signals["Surprise"],
    errors="raise"
)

assert not signals.duplicated(
    subset=["Indicator", "Release_Date"]
).any()

signals["Scaled_Surprise"] = (
    signals["Surprise"] / signals["Surprise_Scale"]
)


# --------------------------------------------------
# 5. Merge with expanded announcement calendar
# --------------------------------------------------

events = signals.merge(
    calendar,
    on=["Event_Type", "Release_Date"],
    how="left",
    validate="many_to_one",
    indicator=True
)

print("\nEconomic Surprise Calendar Merge:")
print(events["_merge"].value_counts())

assert (events["_merge"] == "both").all()

events = events.drop(columns="_merge")

events = events.dropna(
    subset=["Scaled_Surprise"]
).copy()

events["Event_ID"] = (
    events["Event_Type"]
    + "_"
    + events["Release_Date"].dt.strftime("%Y-%m-%d")
)


# --------------------------------------------------
# 6. Construct unified event return dataset
# --------------------------------------------------

records = []

for _, event in events.iterrows():

    position = int(event["Trading_Index"])

    market_window = market.iloc[position:position + 4]

    if len(market_window) != 4:
        raise ValueError("Incomplete T0 to T+3 window.")

    for asset in ASSETS:

        daily_returns = market_window[
            f"{asset}_Daily_Return"
        ].to_numpy()

        assert np.isfinite(daily_returns).all()

        event_return = daily_returns[0]

        cumulative_return = (
            np.prod(1 + daily_returns / 100) - 1
        ) * 100

        record = event.to_dict()

        record.update({
            "Asset": asset,
            "Event_Day_Return": event_return,
            "Event_To_Plus3_Return": cumulative_return
        })

        records.append(record)

panel = pd.DataFrame(records)


# --------------------------------------------------
# 7. Research samples
# --------------------------------------------------

full_sample = panel[
    panel["Trading_Day_Release"]
].copy()

primary_sample = full_sample[
    full_sample["Other_Events_Same_Day"] == 0
].copy()

reduced_sample = primary_sample[
    primary_sample["Other_Events_Plus_Minus3"] == 0
].copy()

samples = {
    "All Trading-Day Releases": full_sample,
    "Primary - No Same-Day Overlap": primary_sample,
    "Reduced Overlap": reduced_sample
}

sample_sizes = pd.DataFrame({
    name: dataset.groupby("Indicator")["Event_ID"].nunique()
    for name, dataset in samples.items()
}).fillna(0).astype(int)

print("\nResearch Sample Sizes:")
print(sample_sizes)


# --------------------------------------------------
# 8. Leave-one-out sensitivity
# --------------------------------------------------

def calculate_slope(x, y):

    centred_x = x - x.mean()

    denominator = np.sum(centred_x ** 2)

    if denominator < 1e-12:
        return np.nan

    return (
        np.sum(centred_x * (y - y.mean()))
        / denominator
    )


def leave_one_out(x, y):

    estimates = []

    for i in range(len(x)):

        estimates.append(
            calculate_slope(
                np.delete(x, i),
                np.delete(y, i)
            )
        )

    return np.asarray(estimates)


# --------------------------------------------------
# 9. Estimate robust regressions
# --------------------------------------------------

HORIZONS = {
    "Event Day": "Event_Day_Return",
    "Event to T+3": "Event_To_Plus3_Return"
}

INDICATORS = [
    "Headline CPI",
    "Core CPI",
    "GDP",
    "Unemployment",
    "NFP",
    "AHE",
    "Monetary Policy"
]

regression_records = []

for sample_name, dataset in samples.items():

    for indicator in INDICATORS:

        for asset in ASSETS:

            group = dataset[
                (dataset["Indicator"] == indicator)
                & (dataset["Asset"] == asset)
            ].sort_values("Release_Date")

            for horizon, return_column in HORIZONS.items():

                model_data = group[
                    ["Scaled_Surprise", return_column]
                ].dropna()

                x = model_data["Scaled_Surprise"].to_numpy()
                y = model_data[return_column].to_numpy()

                result = {
                    "Sample": sample_name,
                    "Indicator": indicator,
                    "Asset": asset,
                    "Horizon": horizon,
                    "Observations": len(x)
                }

                if (
                    len(x) < MIN_OBSERVATIONS
                    or np.ptp(x) < 1e-12
                ):

                    result["Model_Status"] = (
                        "Insufficient observations or variation"
                    )

                    regression_records.append(result)

                    continue

                X = sm.add_constant(
                    x,
                    has_constant="add"
                )

                ols = sm.OLS(y, X)

                hc3 = ols.fit(
                    cov_type="HC3",
                    use_t=True
                )

                hac = ols.fit(
                    cov_type="HAC",
                    cov_kwds={
                        "maxlags": 1,
                        "use_correction": True
                    },
                    use_t=True
                )

                loo = leave_one_out(x, y)

                coefficient = hc3.params[1]

                finite_loo = np.isfinite(loo).all()

                sign_stable = (
                    finite_loo
                    and np.all(
                        np.sign(loo) == np.sign(coefficient)
                    )
                )

                confidence_interval = hc3.conf_int()[1]

                result.update({
                    "Model_Status": "Estimated",
                    "Coefficient": coefficient,
                    "HC3_Standard_Error": hc3.bse[1],
                    "HC3_P_Value": hc3.pvalues[1],
                    "HAC_P_Value": hac.pvalues[1],
                    "CI_Lower_95": confidence_interval[0],
                    "CI_Upper_95": confidence_interval[1],
                    "R_Squared": hc3.rsquared,
                    "LOO_Min_Coefficient": (
                        np.nanmin(loo)
                        if np.isfinite(loo).any()
                        else np.nan
                    ),
                    "LOO_Max_Coefficient": (
                        np.nanmax(loo)
                        if np.isfinite(loo).any()
                        else np.nan
                    ),
                    "LOO_Sign_Stable": sign_stable
                })

                regression_records.append(result)

results = pd.DataFrame(regression_records)


# --------------------------------------------------
# 10. Multiple-testing adjustment
# --------------------------------------------------

primary_mask = (
    results["Sample"] == "Primary - No Same-Day Overlap"
)

primary = results.loc[primary_mask].copy()

expected_tests = len(INDICATORS) * len(ASSETS) * len(HORIZONS)

assert len(primary) == expected_tests

valid = primary["HC3_P_Value"].notna()

# Keep the full hypothesis family of 84 tests.
# Unavailable tests cannot produce rejections.

p_values = primary["HC3_P_Value"].fillna(1)

reject, adjusted, _, _ = multipletests(
    p_values,
    alpha=ALPHA,
    method="holm"
)

primary["Holm_Adjusted_P"] = np.where(
    valid, adjusted, np.nan
)

primary["Holm_Significant"] = reject & valid.to_numpy()

results.loc[
    primary.index, "Holm_Adjusted_P"
] = primary["Holm_Adjusted_P"]

results.loc[
    primary.index, "Holm_Significant"
] = primary["Holm_Significant"]


# --------------------------------------------------
# 11. Compare robustness across samples
# --------------------------------------------------

comparison = results.pivot(
    index=["Indicator", "Asset", "Horizon"],
    columns="Sample",
    values="Coefficient"
).reset_index()

comparison = comparison.rename(columns={
    "All Trading-Day Releases": "Full_Coefficient",
    "Primary - No Same-Day Overlap": "Primary_Coefficient",
    "Reduced Overlap": "Reduced_Coefficient"
})

comparison["Sign_Consistent_Across_Samples"] = (
    comparison[
        [
            "Full_Coefficient",
            "Primary_Coefficient",
            "Reduced_Coefficient"
        ]
    ].notna().all(axis=1)
    &
    (
        np.sign(comparison["Full_Coefficient"])
        == np.sign(comparison["Primary_Coefficient"])
    )
    &
    (
        np.sign(comparison["Primary_Coefficient"])
        == np.sign(comparison["Reduced_Coefficient"])
    )
)


# --------------------------------------------------
# 12. Final diagnostics
# --------------------------------------------------

print("\nTotal Planned Primary Hypotheses:")
print(expected_tests)

print("\nSuccessfully Estimated Primary Hypotheses:")
print(valid.sum())

print("\nUnadjusted Significant Results:")
print((primary["HC3_P_Value"] < ALPHA).sum())

print("\nHolm-Adjusted Significant Results:")
print(primary["Holm_Significant"].sum())

print("\nResults Surviving Multiple-Testing Correction:")

print(
    primary[
        primary["Holm_Significant"]
    ][[
        "Indicator",
        "Asset",
        "Horizon",
        "Observations",
        "Coefficient",
        "HC3_P_Value",
        "Holm_Adjusted_P",
        "HAC_P_Value",
        "LOO_Sign_Stable",
        "R_Squared"
    ]].round(4).to_string(index=False)
)

print("\nSignificance Summary by Indicator:")

significance_summary = primary.groupby("Indicator").agg(
    Planned_Tests=("Asset", "size"),

    Valid_Tests=("HC3_P_Value", "count"),

    Unadjusted_Significant=(
        "HC3_P_Value",
        lambda x: (x < ALPHA).sum()
    ),

    Holm_Significant=(
        "Holm_Significant", "sum"
    )
)

print(significance_summary)

print("\nEvent-Day Coefficient Robustness:")

print(
    comparison[
        comparison["Horizon"] == "Event Day"
    ].round(3).to_string(index=False)
)


# --------------------------------------------------
# 13. Save datasets
# --------------------------------------------------

calendar.to_csv(
    PROCESSED_DIR / "expanded_event_calendar.csv",
    index=False
)

panel.to_csv(
    PROCESSED_DIR / "unified_economic_event_returns.csv",
    index=False
)

results.to_csv(
    PROCESSED_DIR / "event_study_robustness_results.csv",
    index=False
)

comparison.to_csv(
    PROCESSED_DIR / "event_study_sample_comparison.csv",
    index=False
)

significance_summary.to_csv(
    PROCESSED_DIR / "event_study_significance_summary.csv"
)

print("\nEvent study robustness analysis successfully saved.")


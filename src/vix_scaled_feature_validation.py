from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
PROCESSED = ROOT / "data" / "processed"

df = pd.read_csv(
    PROCESSED / "predictive_vix_timing_audit.csv",
    parse_dates=["Date", "Feature_As_Of_Date"]
)


# ============================================================
# 1. Reproduce the original scaling convention
# ============================================================

df["Original_Reconstructed_Scaled"] = (
    df["Reconstructed_Original_VIX_Change"] / 5
)

df["Conservative_VIX_Feature_Scaled"] = (
    df["Conservative_VIX_Change"] / 5
)

df["Reproduction_Error"] = (
    df["Prior_VIX_Change_5D"]
    - df["Original_Reconstructed_Scaled"]
).abs()

df["Original_Feature_Reproduced"] = np.isclose(
    df["Prior_VIX_Change_5D"],
    df["Original_Reconstructed_Scaled"],
    atol=1e-8,
    rtol=0
)

df["Conservative_Feature_Changed"] = ~np.isclose(
    df["Prior_VIX_Change_5D"],
    df["Conservative_VIX_Feature_Scaled"],
    atol=1e-8,
    rtol=0
)

df["Absolute_Scaled_Feature_Difference"] = (
    df["Prior_VIX_Change_5D"]
    - df["Conservative_VIX_Feature_Scaled"]
).abs()

df["Absolute_VIX_Point_Difference"] = (
    df["Absolute_Scaled_Feature_Difference"] * 5
)


# ============================================================
# 2. Original feature validation
# ============================================================

print("\nCorrected VIX Feature Validation:")

print("Total observations:", len(df))

print(
    "Original features reproduced:",
    int(df["Original_Feature_Reproduced"].sum())
)

print(
    "Reproduction failures:",
    int((~df["Original_Feature_Reproduced"]).sum())
)

print(
    "Maximum reproduction error:",
    df["Reproduction_Error"].max()
)

print(
    "Changed conservative feature observations:",
    int(df["Conservative_Feature_Changed"].sum())
)


# ============================================================
# 3. Impact by forecasting sample
# ============================================================

daily = df.drop_duplicates(
    subset=["Date"]
).copy()

summary = daily.groupby("Sample").agg(
    Trading_Days=("Date", "size"),
    Original_Features_Reproduced=(
        "Original_Feature_Reproduced", "sum"
    ),
    Affected_Holiday_Endpoints=(
        "PIT_Endpoint_Affected", "sum"
    ),
    Changed_Features=(
        "Conservative_Feature_Changed", "sum"
    ),
    Mean_Absolute_VIX_Point_Difference=(
        "Absolute_VIX_Point_Difference", "mean"
    ),
    Maximum_Absolute_VIX_Point_Difference=(
        "Absolute_VIX_Point_Difference", "max"
    )
)

summary["Changed_Features_Pct"] = (
    summary["Changed_Features"]
    / summary["Trading_Days"]
    * 100
)

print("\nCorrected Feature Impact by Sample:")
print(summary.round(6).to_string())


# ============================================================
# 4. Holiday-specific impact
# ============================================================

print("\nHoliday Endpoint Impact:")

print(
    pd.crosstab(
        daily["PIT_Endpoint_Affected"],
        daily["Conservative_Feature_Changed"],
        rownames=["Holiday_Endpoint_Affected"],
        colnames=["Feature_Changed"]
    )
)


# ============================================================
# 5. Largest feature differences
# ============================================================

print("\nLargest Conservative Feature Differences:")

print(
    daily.nlargest(
        10,
        "Absolute_VIX_Point_Difference"
    )[
        [
            "Date",
            "Sample",
            "Prior_VIX_Change_5D",
            "Conservative_VIX_Feature_Scaled",
            "Absolute_VIX_Point_Difference"
        ]
    ].to_string(index=False)
)


# ============================================================
# 6. Save diagnostic datasets
# ============================================================

df.to_csv(
    PROCESSED / "predictive_vix_scaled_lineage_audit.csv",
    index=False
)

summary.to_csv(
    PROCESSED / "predictive_vix_scaled_impact_summary.csv"
)

print("\nDatasets Saved: 2")
print("Original research datasets overwritten: False")
print("\nCorrected VIX feature validation completed.")
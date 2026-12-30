import pandas as pd
from pathlib import Path

# Load macroeconomic features
file_path = Path("data") / "processed" / "macro_features.csv"

df = pd.read_csv(file_path)

# Convert Date column
df["Date"] = pd.to_datetime(df["Date"])


def audit_macro_features(df):

    # Total number of observations
    total_observations = df.shape[0]

    # Missing values
    missing_values = df.isna().sum()

    # Missing percentages
    missing_percentage = (
        missing_values / total_observations
    ) * 100

    # Create missing values summary
    missing_summary = pd.DataFrame({
        "Missing_Values": missing_values,
        "Missing_Percentage": missing_percentage.round(2)
    })

    # First valid date for CPI
    first_valid_cpi = df.loc[
        df["CPI_YoY_Pct"].notna(), "Date"
    ].min()

    # First valid date for GDP
    first_valid_gdp = df.loc[
        df["GDP_Nominal_YoY_Pct"].notna(), "Date"
    ].min()

    # Dates with missing unemployment changes
    missing_unemployment_dates = df.loc[
        df["Unemployment_Change_PP"].isna(),
        "Date"
    ]

    # Duplicate dates
    duplicate_dates = df["Date"].duplicated().sum()

    # Check chronological order
    chronological_order = df["Date"].is_monotonic_increasing

    # Return audit results
    return {
        "Total_Observations": total_observations,
        "Missing_Summary": missing_summary,
        "First_Valid_CPI": first_valid_cpi,
        "First_Valid_GDP": first_valid_gdp,
        "Missing_Unemployment_Dates": missing_unemployment_dates,
        "Duplicate_Dates": duplicate_dates,
        "Chronological_Order": chronological_order
    }


# Run the audit
audit_results = audit_macro_features(df)

# Display results
for key, value in audit_results.items():

    print(f"\n{key}:")
    print(value)

features_to_check = [
    "CPI_YoY_Pct",
    "GDP_Nominal_YoY_Pct",
    "Unemployment_Change_PP"
]

for feature in features_to_check:

    first_valid_date = df.loc[
        df[feature].notna(), "Date"
    ].min()

    missing_after_first_valid = df.loc[
        (df["Date"] >= first_valid_date)
        & (df[feature].isna())
    ]

    print(f"\nFeature: {feature}")

    print(f"First valid date: {first_valid_date}")

    print(
        "Missing observations after first valid date:",
        len(missing_after_first_valid)
    )


interest_rate_check = df[
    [
        "Date",
        "Federal_Funds_Rate",
        "Federal_Funds_Change_PP"
    ]
].copy()

interest_rate_check["Observed_Daily_Change_PP"] = (
    interest_rate_check["Federal_Funds_Rate"].diff()
)

print("\nFederal Funds Rate Diagnostic:")

print(
    interest_rate_check.tail(25).to_string(index=False)
)
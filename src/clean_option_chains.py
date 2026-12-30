from pathlib import Path
from datetime import datetime, timezone, timedelta
import csv
import hashlib
import io
import re

import numpy as np
import pandas as pd


# ============================================================
# 1. PROJECT DIRECTORIES AND CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

RAW_DIR = PROJECT_ROOT / "data" / "raw" / "options"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"

INPUT_FILE = RAW_DIR / "SPX_options_chain.csv"

TARGET_ROOT = "SPXW"

MAX_RELATIVE_SPREAD_PCT = 25.0

NEAR_MONEY_BAND = 0.05

PROCESSED_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# 2. LOAD RAW CSV AND VERIFY STRUCTURE
# ============================================================

raw_bytes = INPUT_FILE.read_bytes()

file_hash = hashlib.sha256(raw_bytes).hexdigest()

try:

    raw_text = raw_bytes.decode("utf-8-sig")

except UnicodeDecodeError:

    raw_text = raw_bytes.decode("cp1252")

rows = list(csv.reader(io.StringIO(raw_text)))

rows = [
    row for row in rows
    if any(cell.strip() for cell in row)
]

expected_header = [
    "Expiration Date",
    "Calls",
    "Last Sale",
    "Net",
    "Bid",
    "Ask",
    "Volume",
    "IV",
    "Delta",
    "Gamma",
    "Open Interest",
    "Strike",
    "Puts",
    "Last Sale",
    "Net",
    "Bid",
    "Ask",
    "Volume",
    "IV",
    "Delta",
    "Gamma",
    "Open Interest"
]

header_candidates = [
    i for i, row in enumerate(rows)
    if [cell.strip() for cell in row] == expected_header
]

if len(header_candidates) != 1:

    raise ValueError(
        "CSV structure differs from the inspected Cboe format."
    )

header_index = header_candidates[0]

metadata_rows = rows[:header_index]

data_rows = rows[header_index + 1:]

malformed_rows = [
    row for row in data_rows
    if len(row) != 22
]

if malformed_rows:

    raise ValueError(
        f"Malformed option rows: {len(malformed_rows)}"
    )


# ============================================================
# 3. EXTRACT SNAPSHOT METADATA
# ============================================================

metadata_cells = [
    cell.strip()
    for row in metadata_rows
    for cell in row
]


def extract_metadata(prefix):

    matches = [
        cell for cell in metadata_cells
        if cell.startswith(prefix)
    ]

    if not matches:

        raise ValueError(
            f"Missing metadata field: {prefix}"
        )

    return matches[0][len(prefix):].strip()


spot_price = float(
    extract_metadata("Last:").replace(",", "")
)

if not np.isfinite(spot_price) or spot_price <= 0:

    raise ValueError("Invalid SPX index level.")

timestamp_text = extract_metadata("Date:")

timestamp_match = re.fullmatch(
    r"(.+?)\s+GMT([+-])(\d{1,2})(?::(\d{2}))?",
    timestamp_text
)

if timestamp_match is None:

    raise ValueError(
        f"Unrecognised timestamp format: {timestamp_text}"
    )

date_text, sign, hours, minutes = timestamp_match.groups()

offset = timedelta(
    hours=int(hours),
    minutes=int(minutes or 0)
)

if sign == "-":

    offset = -offset

snapshot_timestamp = datetime.strptime(
    date_text,
    "%B %d, %Y, %I:%M %p"
).replace(
    tzinfo=timezone(offset)
)

snapshot_utc = pd.Timestamp(
    snapshot_timestamp
).tz_convert("UTC")

snapshot_et = snapshot_utc.tz_convert(
    "America/New_York"
)

snapshot_date_et = pd.Timestamp(
    snapshot_et.date()
)

print("\nSnapshot Metadata:")

print(f"Underlying: SPX")
print(f"Recorded SPX Level: {spot_price}")
print(f"Source Timestamp: {timestamp_text}")
print(f"UTC Timestamp: {snapshot_utc}")
print(f"New York Timestamp: {snapshot_et}")
print(f"SHA256: {file_hash}")

print(
    "Individual Quote Timestamps Available: False"
)


# ============================================================
# 4. ASSIGN UNIQUE COLUMN NAMES
# ============================================================

columns = [
    "Expiration_Date",
    "Call_Symbol",
    "Call_Last",
    "Call_Net",
    "Call_Bid",
    "Call_Ask",
    "Call_Volume",
    "Call_Vendor_IV",
    "Call_Vendor_Delta",
    "Call_Vendor_Gamma",
    "Call_Open_Interest",
    "Strike_Price",
    "Put_Symbol",
    "Put_Last",
    "Put_Net",
    "Put_Bid",
    "Put_Ask",
    "Put_Volume",
    "Put_Vendor_IV",
    "Put_Vendor_Delta",
    "Put_Vendor_Gamma",
    "Put_Open_Interest"
]

wide = pd.DataFrame(
    data_rows,
    columns=columns
)

print("\nWide Option Chain Shape:")
print(wide.shape)


# ============================================================
# 5. CONVERT WIDE FORMAT INTO LONG FORMAT
# ============================================================

parts = []

for option_type in ["Call", "Put"]:

    prefix = f"{option_type}_"

    side_columns = [
        column for column in wide.columns
        if column.startswith(prefix)
    ]

    part = wide[
        ["Expiration_Date", "Strike_Price"]
        + side_columns
    ].copy()

    part = part.rename(
        columns={
            column: column.replace(prefix, "", 1)
            for column in side_columns
        }
    )

    part = part.rename(
        columns={
            "Symbol": "Contract_Symbol",
            "Vendor_IV": "Vendor_IV_Raw"
        }
    )

    part["Option_Type"] = option_type

    parts.append(part)

options = pd.concat(
    parts,
    ignore_index=True
)

options["Snapshot_ID"] = file_hash[:16]

options["Source_File"] = INPUT_FILE.name

options["Snapshot_Timestamp_UTC"] = snapshot_utc

options["Snapshot_Timestamp_ET"] = snapshot_et

options["Snapshot_Date_ET"] = snapshot_date_et

options["Spot_Price"] = spot_price

print("\nPotential Individual Option Records:")
print(len(options))


# ============================================================
# 6. STANDARDISE DATA TYPES
# ============================================================

numeric_columns = [
    "Strike_Price",
    "Last",
    "Net",
    "Bid",
    "Ask",
    "Volume",
    "Open_Interest",
    "Vendor_Delta",
    "Vendor_Gamma"
]

for column in numeric_columns:

    options[column] = pd.to_numeric(
        options[column].astype(str).str.replace(
            ",", "", regex=False
        ),
        errors="coerce"
    )

options["Expiration_Date"] = pd.to_datetime(
    options["Expiration_Date"],
    format="%a %b %d %Y",
    errors="coerce"
)

options["Contract_Symbol"] = (
    options["Contract_Symbol"]
    .str.strip()
    .str.replace(r"\s+", "", regex=True)
    .str.upper()
)

options["Days_To_Expiration"] = (
    options["Expiration_Date"] - snapshot_date_et
).dt.days

options["Strike_To_Spot"] = (
    options["Strike_Price"] / spot_price
)

options["Log_Strike_To_Spot"] = np.log(
    options["Strike_To_Spot"].where(
        options["Strike_To_Spot"] > 0
    )
)


# ============================================================
# 7. DECODE AND VALIDATE CONTRACT SYMBOLS
# ============================================================

decoded = options["Contract_Symbol"].str.extract(
    r"^(?P<Root>[A-Z0-9]{1,6})"
    r"(?P<Encoded_Date>\d{6})"
    r"(?P<Encoded_Type>[CP])"
    r"(?P<Encoded_Strike>\d{8})$"
)

options["Contract_Root"] = decoded["Root"]

options["Symbol_Expiration_Date"] = pd.to_datetime(
    decoded["Encoded_Date"],
    format="%y%m%d",
    errors="coerce"
)

options["Symbol_Option_Type"] = (
    decoded["Encoded_Type"].map(
        {"C": "Call", "P": "Put"}
    )
)

options["Symbol_Strike_Price"] = (
    pd.to_numeric(
        decoded["Encoded_Strike"],
        errors="coerce"
    ) / 1000
)

options["Symbol_Parsed"] = decoded.notna().all(axis=1)

options["Expiration_Match"] = (
    options["Expiration_Date"]
    == options["Symbol_Expiration_Date"]
)

options["Option_Type_Match"] = (
    options["Option_Type"]
    == options["Symbol_Option_Type"]
)

options["Strike_Match"] = np.isclose(
    options["Strike_Price"],
    options["Symbol_Strike_Price"],
    atol=0.0005,
    rtol=0,
    equal_nan=False
)

options["Contract_Valid"] = (
    options["Symbol_Parsed"]
    & options["Expiration_Match"]
    & options["Option_Type_Match"]
    & options["Strike_Match"]
    & np.isfinite(options["Strike_Price"])
    & (options["Strike_Price"] > 0)
)

print("\nContract Root Distribution:")

print(
    options["Contract_Root"]
    .fillna("Unrecognised")
    .value_counts()
)

print("\nContract Identifier Validation:")

print(
    f"Unrecognised Symbols: "
    f"{(~options['Symbol_Parsed']).sum()}"
)

print(
    f"Expiration Mismatches: "
    f"{(options['Symbol_Parsed'] & ~options['Expiration_Match']).sum()}"
)

print(
    f"Option Type Mismatches: "
    f"{(options['Symbol_Parsed'] & ~options['Option_Type_Match']).sum()}"
)

print(
    f"Strike Mismatches: "
    f"{(options['Symbol_Parsed'] & ~options['Strike_Match']).sum()}"
)


# ============================================================
# 8. DUPLICATE AND EXPIRATION CHECKS
# ============================================================

options["Duplicate_Contract"] = (
    options["Contract_Symbol"].ne("")
    & options["Contract_Symbol"].duplicated(
        keep=False
    )
)

options["Target_Root"] = (
    options["Contract_Root"] == TARGET_ROOT
)

# Excludes all same-day expiration contracts as well.
options["Future_Expiration"] = (
    options["Days_To_Expiration"] > 0
)

print("\nDuplicate Contract Records:")

print(
    options["Duplicate_Contract"].sum()
)

print("\nExpired or Same-Day SPXW Records:")

print(
    (
        options["Target_Root"]
        & (options["Days_To_Expiration"] <= 0)
    ).sum()
)


# ============================================================
# 9. BID-ASK QUOTE VALIDATION
# ============================================================

options["Finite_Quotes"] = (
    np.isfinite(options["Bid"])
    & np.isfinite(options["Ask"])
)

options["Negative_Quote"] = (
    (options["Bid"] < 0)
    | (options["Ask"] < 0)
)

options["Crossed_Quote"] = (
    options["Bid"] > options["Ask"]
)

options["Zero_Bid_Or_Ask"] = (
    (options["Bid"] == 0)
    | (options["Ask"] == 0)
)

options["Valid_Two_Sided_Quote"] = (
    options["Finite_Quotes"]
    & (options["Bid"] > 0)
    & (options["Ask"] > 0)
    & ~options["Crossed_Quote"]
)

options["Mid_Price"] = (
    (options["Bid"] + options["Ask"]) / 2
).where(
    options["Valid_Two_Sided_Quote"]
)

options["Bid_Ask_Spread"] = (
    options["Ask"] - options["Bid"]
).where(
    options["Valid_Two_Sided_Quote"]
)

options["Relative_Spread_Pct"] = (
    options["Bid_Ask_Spread"]
    / options["Mid_Price"]
    * 100
)


# ============================================================
# 10. CLASSIFY ELIGIBLE AND REJECTED QUOTES
# ============================================================

conditions = [
    ~options["Contract_Valid"],
    options["Duplicate_Contract"],
    ~options["Target_Root"],
    ~options["Future_Expiration"],
    ~options["Finite_Quotes"],
    options["Negative_Quote"],
    options["Crossed_Quote"],
    options["Zero_Bid_Or_Ask"],
    options["Relative_Spread_Pct"]
        > MAX_RELATIVE_SPREAD_PCT
]

statuses = [
    "Invalid Contract Identifier",
    "Duplicate Contract",
    "Non-SPXW Contract",
    "Expired or Same-Day Contract",
    "Missing or Non-Finite Quote",
    "Negative Quote",
    "Crossed Bid-Ask Quote",
    "Zero Bid or Ask",
    "Excessive Relative Spread"
]

options["Quote_Status"] = np.select(
    conditions,
    statuses,
    default="Candidate"
)

options["Candidate_Quote"] = (
    options["Quote_Status"] == "Candidate"
)

# A candidate quote has passed screening, but individual
# quote freshness is not available from this CSV.
options["Quote_Freshness_Verified"] = False

eligible = options.loc[
    options["Candidate_Quote"]
].copy()

rejected = options.loc[
    ~options["Candidate_Quote"]
].copy()

status_summary = (
    options["Quote_Status"]
    .value_counts()
    .rename_axis("Quote_Status")
    .reset_index(name="Observations")
)

status_summary["Percentage"] = (
    status_summary["Observations"]
    / len(options)
    * 100
)

print("\nQuote Screening Summary:")

print(
    status_summary.round(4).to_string(index=False)
)

print("\nCandidate Quote Dataset Shape:")
print(eligible.shape)

print("\nRejected Quote Dataset Shape:")
print(rejected.shape)


# ============================================================
# 11. SPREAD THRESHOLD SENSITIVITY
# ============================================================

base_eligible = options.loc[
    options["Contract_Valid"]
    & ~options["Duplicate_Contract"]
    & options["Target_Root"]
    & options["Future_Expiration"]
    & options["Valid_Two_Sided_Quote"]
].copy()

spread_records = []

for threshold in [10, 25, 50]:

    selected = base_eligible.loc[
        base_eligible["Relative_Spread_Pct"] <= threshold
    ]

    spread_records.append({
        "Maximum_Relative_Spread_Pct": threshold,
        "Eligible_Contracts": len(selected),
        "Call_Contracts": (
            selected["Option_Type"] == "Call"
        ).sum(),
        "Put_Contracts": (
            selected["Option_Type"] == "Put"
        ).sum(),
        "Expiration_Dates":
            selected["Expiration_Date"].nunique()
    })

spread_sensitivity = pd.DataFrame(
    spread_records
)

print("\nSpread Threshold Sensitivity:")

print(
    spread_sensitivity.to_string(index=False)
)


# ============================================================
# 12. MATCH CALL AND PUT CONTRACTS
# ============================================================

pair_keys = [
    "Snapshot_ID",
    "Expiration_Date",
    "Strike_Price"
]

pair_fields = [
    "Bid",
    "Ask",
    "Mid_Price",
    "Relative_Spread_Pct"
]

calls = eligible.loc[
    eligible["Option_Type"] == "Call",
    pair_keys + pair_fields
].copy()

puts = eligible.loc[
    eligible["Option_Type"] == "Put",
    pair_keys + pair_fields
].copy()

pairs = calls.merge(
    puts,
    on=pair_keys,
    how="inner",
    suffixes=("_Call", "_Put"),
    validate="one_to_one"
)

pairs["Days_To_Expiration"] = (
    pairs["Expiration_Date"] - snapshot_date_et
).dt.days

pairs["Spot_Price"] = spot_price

pairs["Strike_To_Spot"] = (
    pairs["Strike_Price"] / spot_price
)

pairs["Call_Minus_Put"] = (
    pairs["Mid_Price_Call"]
    - pairs["Mid_Price_Put"]
)

# Bid-ask interval for the call-minus-put relationship
pairs["Parity_Interval_Lower"] = (
    pairs["Bid_Call"] - pairs["Ask_Put"]
)

pairs["Parity_Interval_Upper"] = (
    pairs["Ask_Call"] - pairs["Bid_Put"]
)

pairs["Near_Money"] = (
    (
        pairs["Strike_To_Spot"] - 1
    ).abs() <= NEAR_MONEY_BAND
)

print("\nMatched Call and Put Pairs:")
print(len(pairs))

print("\nNear-Money Matched Pairs:")
print(pairs["Near_Money"].sum())


# ============================================================
# 13. EXPIRATION COVERAGE
# ============================================================

expiration_summary = (
    base_eligible
    .groupby("Expiration_Date")
    .agg(
        Days_To_Expiration=(
            "Days_To_Expiration", "first"
        ),
        Valid_Two_Sided_Quotes=(
            "Contract_Symbol", "count"
        )
    )
)

eligible_summary = (
    eligible
    .groupby("Expiration_Date")
    .agg(
        Candidate_Quotes=("Contract_Symbol", "count"),
        Call_Quotes=(
            "Option_Type",
            lambda x: (x == "Call").sum()
        ),
        Put_Quotes=(
            "Option_Type",
            lambda x: (x == "Put").sum()
        ),
        Minimum_Strike=("Strike_Price", "min"),
        Maximum_Strike=("Strike_Price", "max"),
        Median_Spread_Pct=(
            "Relative_Spread_Pct", "median"
        )
    )
)

pair_summary = (
    pairs
    .groupby("Expiration_Date")
    .agg(
        Matched_Pairs=("Strike_Price", "count"),
        Near_Money_Pairs=("Near_Money", "sum")
    )
)

expiration_summary = (
    expiration_summary
    .join(eligible_summary, how="left")
    .join(pair_summary, how="left")
    .reset_index()
)

count_columns = [
    "Candidate_Quotes",
    "Call_Quotes",
    "Put_Quotes",
    "Matched_Pairs",
    "Near_Money_Pairs"
]

expiration_summary[count_columns] = (
    expiration_summary[count_columns]
    .fillna(0)
    .astype(int)
)

expiration_summary["Preliminary_Analysis_Candidate"] = (
    (expiration_summary["Call_Quotes"] >= 10)
    & (expiration_summary["Put_Quotes"] >= 10)
    & (expiration_summary["Near_Money_Pairs"] >= 5)
)

print("\nExpiration Coverage:")

print(
    expiration_summary.head(30)
    .round(4)
    .to_string(index=False)
)


# ============================================================
# 14. SELECT PRELIMINARY MATURITY CANDIDATES
# ============================================================

target_maturities = [7, 30, 60, 90, 180]

maturity_candidates = expiration_summary.loc[
    expiration_summary["Preliminary_Analysis_Candidate"]
].copy()

selected_maturities = []

if not maturity_candidates.empty:

    for target in target_maturities:

        distance = (
            maturity_candidates["Days_To_Expiration"]
            - target
        ).abs()

        closest = maturity_candidates.loc[
            distance.idxmin()
        ].to_dict()

        closest["Target_Maturity_Days"] = target

        closest["Distance_From_Target_Days"] = abs(
            closest["Days_To_Expiration"] - target
        )

        selected_maturities.append(closest)

maturity_selection = pd.DataFrame(
    selected_maturities,
    columns=list(expiration_summary.columns)
    + [
        "Target_Maturity_Days",
        "Distance_From_Target_Days"
    ]
)

print("\nPreliminary Maturity Selection:")

if maturity_selection.empty:

    print("No expirations passed the preliminary screen.")

else:

    print(
        maturity_selection[
            [
                "Target_Maturity_Days",
                "Expiration_Date",
                "Days_To_Expiration",
                "Distance_From_Target_Days",
                "Candidate_Quotes",
                "Matched_Pairs",
                "Near_Money_Pairs",
                "Median_Spread_Pct"
            ]
        ].to_string(index=False)
    )


# ============================================================
# 15. FINAL STRUCTURAL VALIDATION
# ============================================================

validation = {
    "Raw_Strike_Expiration_Rows": len(wide),

    "Potential_Option_Records": len(options),

    "Candidate_Quotes": len(eligible),

    "Rejected_Quotes": len(rejected),

    "Record_Count_Reconciled": (
        len(options) == len(wide) * 2
        and len(options) == len(eligible) + len(rejected)
    ),

    "Duplicate_Candidate_Contracts": int(
        eligible["Contract_Symbol"].duplicated().sum()
    ),

    "Invalid_Candidate_Midpoints": int(
        (
            ~np.isfinite(eligible["Mid_Price"])
            | (eligible["Mid_Price"] <= 0)
        ).sum()
    ),

    "Expired_Candidate_Contracts": int(
        (eligible["Days_To_Expiration"] <= 0).sum()
    ),

    "Candidate_Expiration_Dates":
        eligible["Expiration_Date"].nunique(),

    "Matched_Call_Put_Pairs": len(pairs),

    "Quote_Freshness_Verified": False,

    "Preliminary_Analysis_Expirations": int(
        expiration_summary[
            "Preliminary_Analysis_Candidate"
        ].sum()
    )
}

print("\nFinal Structural Validation:")

for key, value in validation.items():

    print(f"{key}: {value}")

if (
    not validation["Record_Count_Reconciled"]
    or validation["Duplicate_Candidate_Contracts"] != 0
    or validation["Invalid_Candidate_Midpoints"] != 0
    or validation["Expired_Candidate_Contracts"] != 0
):

    raise RuntimeError(
        "Options chain structural validation failed."
    )


# ============================================================
# 16. SAVE DATA PROVENANCE
# ============================================================

metadata = pd.DataFrame([{
    "Source": "Cboe Manual CSV Export",
    "Underlying": "SPX",
    "Target_Option_Root": TARGET_ROOT,
    "Source_File": INPUT_FILE.name,
    "SHA256": file_hash,
    "Snapshot_Timestamp_UTC": snapshot_utc,
    "Snapshot_Timestamp_ET": snapshot_et,
    "Spot_Price": spot_price,
    "Spread_Threshold_Pct": MAX_RELATIVE_SPREAD_PCT,
    "Near_Money_Band": NEAR_MONEY_BAND,
    "Quote_Freshness_Verified": False
}])


# ============================================================
# 17. SAVE PROCESSED DATASETS
# ============================================================

outputs = {
    "option_chain_all_records.csv": options,

    "option_chain_candidates.csv": eligible,

    "option_chain_rejected.csv": rejected,

    "option_chain_screening_summary.csv": status_summary,

    "option_chain_spread_sensitivity.csv":
        spread_sensitivity,

    "option_chain_matched_pairs.csv": pairs,

    "option_chain_expiration_summary.csv":
        expiration_summary,

    "option_chain_maturity_selection.csv":
        maturity_selection,

    "option_chain_metadata.csv": metadata,

    "option_chain_validation.csv":
        pd.DataFrame([validation])
}

for filename, dataframe in outputs.items():

    dataframe.to_csv(
        PROCESSED_DIR / filename,
        index=False
    )

print("\nDatasets Saved:")
print(len(outputs))

if eligible.empty:

    print(
        "\nWARNING: No candidate quotes remain. "
        "A fresh market snapshot is required."
    )

elif maturity_candidates.empty:

    print(
        "\nWARNING: Quotes are available, but no expiration "
        "passed the preliminary coverage requirements."
    )

else:

    print(
        "\nCandidate expirations identified. "
        "Quote timing and economic consistency checks "
        "remain necessary."
    )

print("\nOptions chain cleaning successfully completed.")


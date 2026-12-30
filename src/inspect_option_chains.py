from pathlib import Path
from collections import Counter
from datetime import datetime, timezone

import csv
import hashlib
import io

import pandas as pd


# ============================================================
# 1. PROJECT DIRECTORIES
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

RAW_DIR = PROJECT_ROOT / "data" / "raw" / "options"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"

RAW_DIR.mkdir(parents=True, exist_ok=True)
PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

files = sorted(RAW_DIR.glob("*.csv"))

if not files:

    raise FileNotFoundError(
        f"No options CSV files found in: {RAW_DIR}"
    )


# ============================================================
# 2. INSPECT EACH RAW OPTION CHAIN
# ============================================================

inventory = []

for file in files:

    print("\n" + "=" * 70)
    print(f"File: {file.name}")
    print("=" * 70)

    raw_bytes = file.read_bytes()

    file_hash = hashlib.sha256(
        raw_bytes
    ).hexdigest()

    try:

        text = raw_bytes.decode("utf-8-sig")

        encoding = "utf-8-sig"

    except UnicodeDecodeError:

        text = raw_bytes.decode("cp1252")

        encoding = "cp1252"

    rows = list(
        csv.reader(io.StringIO(text))
    )

    rows = [
        row for row in rows
        if any(cell.strip() for cell in row)
    ]

    print("\nFile Size (Bytes):")
    print(len(raw_bytes))

    print("\nSHA256:")
    print(file_hash)

    print("\nEncoding:")
    print(encoding)

    print("\nNon-Empty CSV Rows:")
    print(len(rows))

    print("\nFirst 10 CSV Rows:")

    for index, row in enumerate(rows[:10]):

        print(f"Row {index}: {row}")


    # ========================================================
    # 3. DETECT POTENTIAL TABLE HEADERS
    # ========================================================

    candidate_headers = []

    for index, row in enumerate(rows):

        columns = [
            value.strip().lower()
            for value in row
        ]

        has_strike = any(
            "strike" in value
            for value in columns
        )

        has_bid = any(
            "bid" in value
            for value in columns
        )

        has_ask = any(
            "ask" in value
            for value in columns
        )

        if has_strike and has_bid and has_ask:

            candidate_headers.append(index)

    print("\nPotential Header Rows:")
    print(candidate_headers[:20])

    if not candidate_headers:

        print(
            "No standard options header detected. "
            "Manual schema inspection required."
        )

        inventory.append({
            "Filename": file.name,
            "SHA256": file_hash,
            "Encoding": encoding,
            "Total_Rows": len(rows),
            "Header_Row": None,
            "Header_Columns": None,
            "Potential_Data_Rows": None,
            "Status": "Header Not Detected"
        })

        continue


    # ========================================================
    # 4. INSPECT DETECTED COLUMNS
    # ========================================================

    header_index = candidate_headers[0]

    header = rows[header_index]

    print("\nDetected Header:")

    for index, column in enumerate(header):

        print(f"{index}: {column}")

    duplicate_columns = {
        column: count

        for column, count in Counter(header).items()

        if count > 1
    }

    print("\nRepeated Column Names:")
    print(duplicate_columns)

    table_rows = rows[header_index + 1:]

    row_width_counts = Counter(
        len(row) for row in table_rows
    )

    print("\nTable Row Width Distribution:")
    print(dict(row_width_counts))

    header_width = len(header)

    data_rows = [
        row for row in table_rows

        if len(row) == header_width

        and row != header
    ]

    print("\nPotential Data Shape:")
    print((len(data_rows), header_width))

    print("\nFirst Three Potential Data Rows:")

    for row in data_rows[:3]:

        print(row)


    # ========================================================
    # 5. RECORD FILE PROVENANCE
    # ========================================================

    inventory.append({
        "Filename": file.name,
        "Source": "Cboe Manual Options CSV Export",
        "SHA256": file_hash,
        "Encoding": encoding,
        "File_Size_Bytes": len(raw_bytes),
        "Total_Rows": len(rows),
        "Header_Row": header_index,
        "Header_Columns": header_width,
        "Potential_Data_Rows": len(data_rows),
        "Header_Candidates": len(candidate_headers),
        "Inspection_Timestamp_UTC":
            datetime.now(timezone.utc).isoformat(),
        "Status": "Header Detected"
    })


# ============================================================
# 6. SAVE RAW DATA INVENTORY
# ============================================================

inventory_df = pd.DataFrame(inventory)

inventory_df.to_csv(
    PROCESSED_DIR / "option_chain_file_inventory.csv",
    index=False
)

print("\nOptions Chain File Inventory:")
print(inventory_df.to_string(index=False))

print("\nRaw Options Chain Inspection Completed.")


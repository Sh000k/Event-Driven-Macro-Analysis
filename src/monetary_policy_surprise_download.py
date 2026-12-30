from pathlib import Path
from zipfile import ZipFile, is_zipfile

import pandas as pd
import requests
import hashlib


# --------------------------------------------------
# 1. Configuration
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parents[1]

RAW_DIR = BASE_DIR / "data" / "raw"

RAW_DIR.mkdir(parents=True, exist_ok=True)

ZIP_PATH = RAW_DIR / "monetary-policy-surprises.zip"

URL = (
    "https://www.frbsf.org/wp-content/uploads/"
    "monetary-policy-surprises.zip"
)


# --------------------------------------------------
# 2. Download source data
# --------------------------------------------------

if not ZIP_PATH.exists():

    response = requests.get(
        URL,
        headers={"User-Agent": "Mozilla/5.0"},
        timeout=60
    )

    response.raise_for_status()

    ZIP_PATH.write_bytes(response.content)

    print("\nDownload complete.")

else:

    print("\nExisting source dataset found.")


if not is_zipfile(ZIP_PATH):
    raise ValueError("Downloaded file is not a valid ZIP archive.")


# Source fingerprint for reproducibility

print("\nSource SHA256:")
print(hashlib.sha256(ZIP_PATH.read_bytes()).hexdigest())


# --------------------------------------------------
# 3. Inspect downloaded files
# --------------------------------------------------

with ZipFile(ZIP_PATH) as archive:

    print("\nFiles Inside ZIP:")

    for name in archive.namelist():
        print(name)

    csv_files = [
        name for name in archive.namelist()
        if name.lower().endswith(".csv")
        and not name.startswith("__MACOSX/")
    ]

    print("\nCSV Files Found:")
    print(csv_files)


    # --------------------------------------------------
    # 4. Inspect and save CSV datasets
    # --------------------------------------------------

    for filename in csv_files:

        with archive.open(filename) as file:

            df = pd.read_csv(file)

        print("\n" + "=" * 60)

        print(f"\nDataset: {filename}")

        print("\nDataset Shape:")
        print(df.shape)

        print("\nColumn Names:")
        print(df.columns.tolist())

        print("\nFirst Five Rows:")
        print(df.head().to_string(index=False))

        print("\nLast Five Rows:")
        print(df.tail().to_string(index=False))

        print("\nMissing Values:")
        print(df.isna().sum())

        output_path = RAW_DIR / Path(filename).name

        # Preserve the original source CSV bytes

        output_path.write_bytes(
            archive.read(filename)
        )

        print(f"\nDataset saved to: {output_path}")


print("\nMonetary policy data acquisition complete.")


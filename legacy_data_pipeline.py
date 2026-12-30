import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os
import yfinance as yf
from pathlib import Path

from src.data_collection import download_market_data, save_market_data, download_macro_data




def main():
    # Explicitly retain the original macro download previously performed at import.
    download_macro_data()

    start_date = "2020-01-01"
    end_date = "2026-01-01"


    market_data = download_market_data(start_date, end_date)


    print("Data downloaded successfully")

    print("Dataset shape:", market_data.shape)


    save_market_data(market_data)

    saved_data = pd.read_csv(
        "data/raw/market_data.csv",
        header=[0, 1],
        index_col=0
    )


    print("Saved dataset shape:", saved_data.shape)


    print(saved_data.head())


    from src.economic_releases import get_vintage_data
    from src.economic_releases import get_initial_releases
    from src.economic_analysis import analyse_economic_revisions
    from src.data_preparation import prepare_market_data
    from src.data_alignment import build_point_in_time_dataset


    # ==========================================
    # 1D.3A - HISTORICAL VINTAGE DATA ANALYSIS
    # ==========================================

    gdp_before = get_vintage_data(
        "GDP", "2020-01-01", "2020-01-01", "2020-03-31"
    )

    gdp_initial = get_vintage_data(
        "GDP", "2020-01-01", "2020-01-01", "2020-05-15"
    )

    gdp_revised = get_vintage_data(
        "GDP", "2020-01-01", "2020-01-01", "2025-12-31"
    )

    print("\n GDP Before Publication:", gdp_before)
    print("\n Early GDP Estimate:", gdp_initial)
    print("\n Later GDP Vintage:", gdp_revised)


    # ==========================================
    # 1D.3B - INITIAL GDP RELEASES
    # ==========================================

    gdp_releases = get_initial_releases(
        "GDP",
        "2020-01-01",
        "2025-12-31",
        "2025-12-31"
    )

    print("\n Initial Economic Releases")

    print("\n DataFrame Shape:", gdp_releases.shape)
    print("\n First Five Rows:", gdp_releases.head())
    print("\n Last Five Rows:", gdp_releases.tail())
    print("\n Missing Values:", gdp_releases.isna().sum())

    print(
        "\n Duplicate Observation Dates:",
        gdp_releases["Observation_Date"].duplicated().sum()
    )

    print(
        "\n Earliest Release Date:",
        gdp_releases["Release_Date"].min()
    )

    print(
        "\n Latest Release Date:",
        gdp_releases["Release_Date"].max()
    )


    # ==========================================
    # 1D.3C.1 - REVISED GDP DATA
    # ==========================================

    gdp_revised = get_vintage_data(
        "GDP", "2020-01-01", "2025-12-31", "2025-12-31"
    )

    gdp_revised = gdp_revised[["date", "value"]]

    gdp_revised = gdp_revised.rename(columns={
        "date": "Observation_Date",
        "value": "Revised_Value"
    })

    print("\n Revised GDP Data")
    print("\n Dataset Shape:", gdp_revised.shape)
    print("\n First Five Rows:", gdp_revised.head())
    print("\n Last Five Rows:", gdp_revised.tail())
    print("\n Revised Data Missing Values:", gdp_revised.isna().sum())


    # ==========================================
    # 1D.3C.2 - GDP REVISION ANALYSIS
    # ==========================================

    gdp_revision_data, gdp_revision_summary = (
        analyse_economic_revisions(
            gdp_releases,
            gdp_revised
        )
    )

    print("\n GDP Revision Analysis")
    print("\n Dataset Shape:", gdp_revision_data.shape)

    print("\n First Five Rows:")
    print(gdp_revision_data.head().to_string(index=False))

    print("\n Last Five Rows:")
    print(gdp_revision_data.tail().to_string(index=False))

    print("\n Missing Values:")
    print(gdp_revision_data.isna().sum())

    print("\n GDP Revision Summary:")

    for metric, value in gdp_revision_summary.items():
        print(f"{metric}: {value}")


    # ==========================================
    # 1D.3D.1 - COLLECT INITIAL ECONOMIC RELEASES
    # UPDATED SECTION: API REQUEST BATCHING
    # ==========================================

    macro_series = {
        "CPI": "CPIAUCSL",
        "GDP": "GDP",
        "GNP": "GNPCA",
        "FEDFUNDS": "FEDFUNDS",
        "DGS10": "DGS10",
        "UNRATE": "UNRATE",
        "VIX": "VIXCLS"
    }

    initial_release_datasets = {}

    daily_indicators = ["DGS10", "VIX"]

    vintage_windows = [
        ("2018-01-01", "2021-12-31"),
        ("2022-01-01", "2025-12-31")
    ]

    for indicator, series_id in macro_series.items():

        if indicator in daily_indicators:

            batches = []

            for vintage_start, vintage_end in vintage_windows:

                batch_data = get_initial_releases(
                    series_id,
                    "2018-01-01",
                    "2025-12-31",
                    vintage_end,
                    vintage_start=vintage_start
                )

                batches.append(batch_data)

                print(
                    f"{indicator} batch "
                    f"{vintage_start} to {vintage_end}: "
                    f"{batch_data.shape}"
                )

            # Combine historical batches
            release_data = pd.concat(
                batches,
                ignore_index=True
            )

            # Sort by observation and release date
            release_data = release_data.sort_values([
                "Observation_Date",
                "Release_Date"
            ])

            # Retain earliest archived release
            release_data = release_data.drop_duplicates(
                subset=["Observation_Date"],
                keep="first"
            )

            # Sort chronologically
            release_data = release_data.sort_values(
                "Release_Date"
            ).reset_index(drop=True)

        else:

            release_data = get_initial_releases(
                series_id,
                "2018-01-01",
                "2025-12-31",
                "2025-12-31"
            )

        # Store completed dataset
        initial_release_datasets[indicator] = release_data

        print(f"{indicator}: {release_data.shape}")

        print(
            "Valid observations:",
            release_data["Initial_Value"].count()
        )


    # ==========================================
    # 1D.2A - MARKET DATA PREPARATION
    # ==========================================

    market_data = pd.read_csv(
        "data/raw/market_data.csv",
        header=[0, 1],
        index_col=0
    )

    (
        market_prepared,
        market_duplicate,
        market_missing,
        market_earliest,
        market_latest
    ) = prepare_market_data(market_data)

    print("\n Market Data Preparation")
    print("\n Data Shape:", market_prepared.shape)
    print("\n Duplicate Dates:", market_duplicate)
    print("\n Missing Values:", market_missing)
    print("\n Earliest Date:", market_earliest)
    print("\n Latest Date:", market_latest)


    # ==========================================
    # 1D.3D.2 - POINT-IN-TIME DATASET CONSTRUCTION
    # ==========================================

    point_in_time_df = build_point_in_time_dataset(
        market_prepared,
        initial_release_datasets
    )

    print("\n Point-in-Time Dataset")

    print("\n Dataset Shape:")
    print(point_in_time_df.shape)

    print("\n Column Names:")
    print(point_in_time_df.columns.tolist())

    print("\n Missing Values:")
    print(point_in_time_df.isna().sum())

    print("\n Duplicate Dates:")
    print(point_in_time_df["Date"].duplicated().sum())

    print("\n GDP Alignment Sample:")

    print(point_in_time_df[[
        "Date",
        "SPY",
        "GDP_Observation_Date",
        "GDP_Release_Date",
        "GDP_Initial_Value",
        "GDP_Data_Age"
    ]].head(10).to_string(index=False))


    # ==========================================
    # 1D.3D.3 - SAVE PROCESSED DATASET
    # ==========================================

    output_path = Path(
        "data/processed/point_in_time_data.csv"
    )

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    point_in_time_df.to_csv(
        output_path,
        index=False
    )

    print(
        "\n Processed dataset saved to:",
        output_path
    )


if __name__ == "__main__":
    main()

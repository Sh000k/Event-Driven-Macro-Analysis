import pandas as pd
import yfinance as yf

from pathlib import Path

from src.config import FRED_API_KEY as API_KEY
from src.economic_releases import request_fred_observations

def download_market_data(start_date, end_date):

    tickers = ["SPY", "QQQ", "TLT", "GLD", "USO", "UUP"]

    data = yf.download(
        tickers,
        start=start_date,
        end=end_date,
        auto_adjust=True
    )

    return data




def save_market_data(data):
    project_root = Path(__file__).resolve().parents[1]
    raw_data_folder = project_root / "data" / "raw"
    raw_data_folder.mkdir(parents=True, exist_ok=True)
    file_path = raw_data_folder / "market_data.csv"
    data.to_csv(file_path)
    print(f"Market data successfully saved to: {file_path}")




def FRED_data(series_id):
    params = {
        "series_id": series_id,
        "api_key": API_KEY,
        "file_type": "json",
    }
    return request_fred_observations(params, timeout=30)


series = {"CPI": "CPIAUCSL",
          "GDP": "GDP",
          "GNP":"GNPCA",
          "FEDFUNDS": "FEDFUNDS",
          "DGS10": "DGS10",
          "UNRATE": "UNRATE",
          "VIX": "VIXCLS"
          }

def download_macro_data():
    """Download and save the original non-vintage macro series on request."""
    macro_data = {}

    for name, series_id in series.items():
        data = FRED_data(series_id)
        df = pd.DataFrame(data["observations"])
        df = df[["date","value"]]
        df["date"] = pd.to_datetime(df["date"])
        df["value"] = pd.to_numeric(df["value"],errors='coerce')
        df = df.rename(columns={"value": name})
        macro_data[name] = df
        print(name,df.shape)

    combine_macro = None

    for name, df in macro_data.items():
        if combine_macro is None:
            combine_macro = df
        else: 
            combine_macro = pd.merge(combine_macro, df, on="date", how="outer")

    combine_macro = combine_macro.sort_values("date")

    print(combine_macro.head(10))
    print(combine_macro.shape)

    output_path = Path(__file__).resolve().parents[1] / "data" / "raw" / "macro_data.csv"
    output_path.parent.mkdir(parents=True,exist_ok=True)
    combine_macro.to_csv(output_path, index=False)
    print("Macro data saved successfully to:", output_path)

    print("\n Missing values:")
    print(combine_macro.isna().sum())

    print("\n Missing value percentages:")
    print((combine_macro.isna().mean()*100).round(2))

    print("\n Data Ranges:")

    for column in combine_macro.columns:
        if column != "date":
            first_date = combine_macro.loc[combine_macro[column].notna(), "date"].min()
            last_date = combine_macro.loc[combine_macro[column].notna(), "date"].max()
            print(column, first_date, last_date)

    print("\n Duplicate dates:", combine_macro["date"].duplicated().sum())

    print("\n Last Observation Dates:")
    print(combine_macro.tail(10))

    return combine_macro


if __name__ == "__main__":
    download_macro_data()

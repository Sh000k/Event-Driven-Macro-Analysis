import pandas as pd
import requests

from src.config import FRED_API_KEY as API_KEY


def request_fred_observations(params, *, timeout):
    """Request FRED observations without displaying credential-bearing URLs."""
    if not API_KEY:
        raise ValueError("FRED_API_KEY environment variable is not set.")

    series_id = params.get("series_id", "unknown")
    fred_url = "https://api.stlouisfed.org/fred/series/observations"
    try:
        response = requests.get(fred_url, params=params, timeout=timeout)
    except requests.RequestException:
        raise RuntimeError(f"FRED connection failed for {series_id}.") from None

    if not response.ok:
        raise RuntimeError(
            f"FRED request failed for {series_id} (HTTP {response.status_code})."
        )
    try:
        data = response.json()
    except ValueError:
        raise RuntimeError(f"FRED returned invalid JSON for {series_id}.") from None
    if not isinstance(data, dict) or "observations" not in data:
        raise RuntimeError(f"FRED response has no observations for {series_id}.")
    return data


def get_vintage_data(series_id, observation_start, observation_end, vintage_date):

    params = {
        "series_id": series_id,
        "api_key": API_KEY,
        "file_type": 'json',
        "observation_start": observation_start,
        "observation_end": observation_end,
        "realtime_start": vintage_date,
        "realtime_end": vintage_date
    }

    data = request_fred_observations(params, timeout=30)

    df = pd.DataFrame(data["observations"])
    df= df.reindex(columns= [
        "date",
        "value",
        "realtime_start",
        "realtime_end"
    ])

    df["date"] = pd.to_datetime(df["date"])
    df["value"] = pd.to_numeric(df["value"], errors='coerce')
    df["realtime_start"] = pd.to_datetime(df["realtime_start"])
    df["realtime_end"] = pd.to_datetime(df["realtime_end"])

    return df


def get_initial_releases(series_id, observation_start, observation_end, vintage_end, vintage_start="1776-07-04"):

    # Check API key
    if not API_KEY:
        raise ValueError("FRED_API_KEY environment variable is not set.")

    # Define parameters
    params = {
        "series_id": series_id,
        "api_key": API_KEY,
        "file_type": "json",
        "observation_start": observation_start,
        "observation_end": observation_end,
        "realtime_start": vintage_start,
        "realtime_end": vintage_end,
        "output_type": 4
    }

    data = request_fred_observations(params, timeout=60)

    # Create DataFrame
    df = pd.DataFrame(data["observations"])

    # Select required columns
    df = df.reindex(columns=[
        "date",
        "value",
        "realtime_start"
    ])

    # Convert data types
    df["date"] = pd.to_datetime(df["date"])

    df["realtime_start"] = pd.to_datetime(
        df["realtime_start"]
    )

    df["value"] = pd.to_numeric(
        df["value"],
        errors="coerce"
    )

    # Rename columns
    df = df.rename(columns={
        "date": "Observation_Date",
        "value": "Initial_Value",
        "realtime_start": "Release_Date"
    })

    # Sort and reset index
    df = df.sort_values(
        "Release_Date"
    ).reset_index(drop=True)

    # Return DataFrame
    return df


import pandas as pd


def calculate_observation_change(
    df, indicator, months, percentage=True
):
    # Define the relevant column names
    observation_col = f"{indicator}_Observation_Date"
    release_col = f"{indicator}_Release_Date"
    value_col = f"{indicator}_Initial_Value"

    # Extract unique historical economic observations
    history = df[
        [observation_col, release_col, value_col]
    ].dropna().drop_duplicates()

    # Check that each observation has one initial value
    if history[observation_col].duplicated().any():
        raise ValueError(
            f"Duplicate economic observations for {indicator}"
        )

    # Set the observation date as the index
    history = history.set_index(observation_col)

    # Identify the corresponding earlier economic period
    previous_dates = (
        df[observation_col] - pd.DateOffset(months=months)
    )

    # Retrieve the previous observation's value
    previous_values = previous_dates.map(
        history[value_col]
    )

    # Retrieve its historical release date
    previous_releases = previous_dates.map(
        history[release_col]
    )

    # Check that the previous value was already available
    available = (
        (previous_releases < df["Date"])
        & (df[release_col] < df["Date"])
    )

    previous_values = previous_values.where(available)

    # Calculate percentage or absolute change
    if percentage:
        previous_values = previous_values.where(
            previous_values != 0
        )

        change = (
            (df[value_col] / previous_values) - 1
        ) * 100

    else:
        change = df[value_col] - previous_values

    return change


def build_macro_features(df):

    # Copy and sort the dataset
    data = df.copy()

    data["Date"] = pd.to_datetime(data["Date"])

    data = data.sort_values("Date").reset_index(drop=True)

    indicators = [
        "CPI", "GDP", "FEDFUNDS",
        "UNRATE", "DGS10", "VIX"
    ]

    # Convert dates and validate release timing
    for indicator in indicators:

        observation_col = f"{indicator}_Observation_Date"
        release_col = f"{indicator}_Release_Date"

        data[observation_col] = pd.to_datetime(
            data[observation_col]
        )

        data[release_col] = pd.to_datetime(
            data[release_col]
        )

        if (data[release_col] >= data["Date"]).any():
            raise ValueError(
                f"Invalid release timing for {indicator}"
            )

    # Create the feature DataFrame
    features = data[["Date"]].copy()

    # Calculate year-on-year inflation proxy
    features["CPI_YoY_Pct"] = calculate_observation_change(
        data, "CPI", months=12
    )

    # Calculate nominal GDP growth proxy
    features["GDP_Nominal_YoY_Pct"] = (
        calculate_observation_change(
            data, "GDP", months=12
        )
    )

    # Interest rate level
    features["Federal_Funds_Rate"] = (
        data["FEDFUNDS_Initial_Value"]
    )

    # Monthly interest rate change
    features["Federal_Funds_Change_PP"] = (
        calculate_observation_change(
            data, "FEDFUNDS", months=1,
            percentage=False
        )
    )

    # Unemployment rate
    features["Unemployment_Rate"] = (
        data["UNRATE_Initial_Value"]
    )

    # Monthly unemployment change
    features["Unemployment_Change_PP"] = (
        calculate_observation_change(
            data, "UNRATE", months=1,
            percentage=False
        )
    )

    # Treasury yield
    features["Treasury_10Y_Yield"] = (
        data["DGS10_Initial_Value"]
    )

    # Market volatility
    features["VIX"] = data["VIX_Initial_Value"]

    return features
import pandas as pd


def build_point_in_time_dataset(market_df, release_datasets):

    
    aligned_data = market_df.copy()

    
    aligned_data["Date"] = pd.to_datetime(
        aligned_data["Date"]
    ).astype("datetime64[ns]")

    
    aligned_data = aligned_data.sort_values(
        "Date"
    ).reset_index(drop=True)


    if aligned_data["Date"].isna().any():
        raise ValueError("Missing market dates detected.")

    if aligned_data["Date"].duplicated().any():
        raise ValueError("Duplicate market dates detected.")

    
    original_rows = aligned_data.shape[0]

   
    for indicator, release_df in release_datasets.items():

        macro_data = release_df.copy()

        
        macro_data["Observation_Date"] = pd.to_datetime(
            macro_data["Observation_Date"]
        )

        macro_data["Release_Date"] = pd.to_datetime(
            macro_data["Release_Date"]
        ).astype("datetime64[ns]")

        
        if macro_data[
            ["Observation_Date", "Release_Date"]
        ].isna().any().any():
            raise ValueError(f"Missing dates for {indicator}")

        
        macro_data = macro_data.dropna(
            subset=["Initial_Value"]
        )

        
        macro_data = macro_data.sort_values(
            ["Release_Date", "Observation_Date"]
        )

        
        macro_data = macro_data.drop_duplicates(
            subset=["Release_Date"],
            keep="last"
        )

        
        latest_observation = (
            macro_data["Observation_Date"].cummax()
        )

        macro_data = macro_data.loc[
            macro_data["Observation_Date"] == latest_observation
        ]

        
        macro_data = macro_data.rename(columns={
            "Observation_Date": f"{indicator}_Observation_Date",
            "Release_Date": f"{indicator}_Release_Date",
            "Initial_Value": f"{indicator}_Initial_Value"
        })

        
        aligned_data = pd.merge_asof(
            aligned_data,
            macro_data,
            left_on="Date",
            right_on=f"{indicator}_Release_Date",
            direction="backward",
            allow_exact_matches=False
        )

        
        aligned_data[f"{indicator}_Data_Age"] = (
            aligned_data["Date"] -
            aligned_data[f"{indicator}_Release_Date"]
        ).dt.days

        
        invalid_releases = (
            aligned_data[f"{indicator}_Data_Age"] <= 0
        ).sum()

        if invalid_releases > 0:
            raise ValueError(
                f"Invalid release alignment for {indicator}"
            )

    
    if aligned_data.shape[0] != original_rows:
        raise ValueError("Market observation count has changed.")

    return aligned_data
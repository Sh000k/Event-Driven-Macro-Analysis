import pandas as pd


def analyse_economic_revisions(initial_df,revised_df):

    initial_data = initial_df.copy()
    revised_data = revised_df.copy()

    initial_data["Observation_Date"] = pd.to_datetime(initial_data["Observation_Date"])
    revised_data["Observation_Date"] = pd.to_datetime(revised_data["Observation_Date"])

    if (
        initial_data["Observation_Date"].isna().any() or revised_data["Observation_Date"].isna().any()
    ):
        raise ValueError("Missing Observation Dates Detected.")

    merged_data = pd.merge(
        initial_data,
        revised_data,
        on="Observation_Date",
        how="inner",
        validate="one_to_one"
    )

    if (len(merged_data) != len(initial_data) or len(merged_data) != len(revised_data)):
        raise ValueError("Initial And Revised Observations Do Not Match.")

    merged_data = merged_data.sort_values("Observation_Date").reset_index(drop=True)

    merged_data["Revision"] = (merged_data["Revised_Value"]- merged_data["Initial_Value"])

    denominator = merged_data["Initial_Value"].replace(0,float("nan"))

    merged_data["Revision_Percentage"] = (merged_data["Revision"] / denominator)*100

    merged_data["Absolute_Revision"] = (merged_data["Revision"].abs())

    total_observations = merged_data.shape[0]

    valid_revisions = merged_data["Revision"].count()
    average_revision = merged_data["Revision"].mean()
    average_absolute_revision = (merged_data["Absolute_Revision"].mean())
    average_percentage_revision = (merged_data["Revision_Percentage"].mean())
    maximum_revision = merged_data["Revision"].max()
    minimum_revision = merged_data["Revision"].min()
    revision_volitility = merged_data["Revision"].std()
    positive_revisions = (merged_data["Revision"]>0).sum()
    negative_revisions = (merged_data["Revision"]<0).sum()
    unchanged_observations = (merged_data["Revision"]==0).sum()

    revision_summary = {
        "Total Observations": total_observations,
        "Valid Revisions": valid_revisions,
        "Average Revision": average_revision,
        "Average Absolute Revisions": average_absolute_revision,
        "Average Percentage Revision": average_percentage_revision,
        "Maximum Revision": maximum_revision,
        "Minimum Revision": minimum_revision,
        "Revision Volatility": revision_volitility,
        "Positive Revisions": positive_revisions,
        "Negative Revisions": negative_revisions,
        "Unchanged Observations": unchanged_observations
    }

    return merged_data, revision_summary

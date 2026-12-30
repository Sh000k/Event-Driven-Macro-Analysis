import pandas as pd

def prepare_market_data(df):
    market_df = df.copy()

    close_price = market_df["Close"]
    close_price = close_price.reset_index()
    close_price["Date"] = pd.to_datetime(close_price["Date"])
    close_price = close_price.sort_values("Date").reset_index(drop=True)
    duplicate_dates = close_price["Date"].duplicated().sum()
    missing_values = close_price.isna().sum()
    earliest_date = close_price["Date"].min()
    latest_date = close_price["Date"].max()

    return close_price, duplicate_dates, missing_values, earliest_date, latest_date

market_data = pd.read_csv("data/raw/market_data.csv", header=[0, 1], index_col=0)

close_price, duplicate_dates, missing_values, earliest_date, latest_date = prepare_market_data(market_data)

print("\n Market Data Preparation")
print("\n Data Shape:", close_price.shape)
print("\n Data Types:", close_price.dtypes)
print("\n Duplicate Dates:", duplicate_dates)
print("\n Missing Values:", missing_values)
print("\n Earliest Date:", earliest_date)
print("\n Latest Date:", latest_date)
print("\n First Five Rows:", close_price.head())

def prepare_macro_data(df):
    macro_df = df.copy()

    macro_df = macro_df.rename(columns={"date": "Date"})
    macro_df["Date"] = pd.to_datetime(macro_df["Date"])
    macro_df = macro_df.sort_values("Date").reset_index(drop=True)
    macro_duplicates = macro_df["Date"].duplicated().sum()
    macro_missing = macro_df.isna().sum()
    macro_percentage = (macro_df.isna().mean() * 100).round(2)
    macro_earliest = macro_df["Date"].min()
    macro_latest = macro_df["Date"].max()
    return macro_df, macro_duplicates, macro_missing, macro_percentage, macro_earliest, macro_latest

macro_data = pd.read_csv("data/raw/macro_data.csv",header = 0 , index_col=None)

macro_df, macro_duplicates, macro_missing, macro_percentage, macro_earliest, macro_latest = prepare_macro_data(macro_data)

print("\n Macro Data Preparation")
print("\n Data Shape:", macro_df.shape)
print("\n Data Types:", macro_df.dtypes)
print("\n Duplicate Dates:", macro_duplicates)
print("\n Missing Values:", macro_missing)
print("\n Missing Value Percentages:", macro_percentage)
print("\n Earliest Date:", macro_earliest)
print("\n Latest Date:", macro_latest)
print("\n First Five Rows:", macro_df.head())


def analyse_macro_coverage(df, start_date, end_date):
    macro_df = df.copy()
    start_date = pd.to_datetime(start_date)
    end_date = pd.to_datetime(end_date)

    filter_macro = macro_df[(macro_df["Date"]>= start_date) & (macro_df["Date"] <=end_date)]
    macro_result = []

    for column in filter_macro.columns:
        if column != "Date":
            macro_valid = filter_macro[column].notna().sum()
            macro_missing = filter_macro[column].isna().sum()
            macro_percentage = (filter_macro[column].isna().mean()*100).round(2)
            valid_dates = filter_macro.loc[filter_macro[column].notna(),"Date"]
            macro_earliest = valid_dates.min()
            macro_latest = valid_dates.max()
            macro_result.append({
                "Indicator": column,
                "Valid Observations": macro_valid,
                "Missing Observations": macro_missing,
                "Missing Percentage": macro_percentage,
                "Earliest ValidDate": macro_earliest,
                "Latest Valid Date": macro_latest
            })

    summary_df = pd.DataFrame(macro_result)
    return filter_macro, summary_df

market_data = pd.read_csv("data/raw/market_data.csv", header=[0, 1], index_col=0)

close_price, duplicate_dates, missing_values, earliest_date, latest_date = prepare_market_data(market_data)

print("\n Market Data Preparation")
print("\n Data Shape:", close_price.shape)
print("\n Data Types:", close_price.dtypes)
print("\n Duplicate Dates:", duplicate_dates)
print("\n Missing Values:", missing_values)
print("\n Earliest Date:", earliest_date)
print("\n Latest Date:", latest_date)
print("\n First Five Rows:", close_price.head())

macro_data = pd.read_csv("data/raw/macro_data.csv",header = 0 , index_col=None)

macro_df, macro_duplicates, macro_missing, macro_percentage, macro_earliest, macro_latest = prepare_macro_data(macro_data)

print("\n Macro Data Preparation")
print("\n Data Shape:", macro_df.shape)
print("\n Data Types:", macro_df.dtypes)
print("\n Duplicate Dates:", macro_duplicates)
print("\n Missing Values:", macro_missing)
print("\n Missing Value Percentages:", macro_percentage)
print("\n Earliest Date:", macro_earliest)
print("\n Latest Date:", macro_latest)
print("\n First Five Rows:", macro_df.head())

filter_macro, summary_macro = analyse_macro_coverage(macro_df, earliest_date, latest_date)

print("\n Historical Coverage Analysis")
print("\n Filtered Macro Data Shape:", filter_macro.shape)
print("\n Earliest Date in Filtered Date:", filter_macro["Date"].min())
print("\n Latest Date in Filtered Date:", filter_macro["Date"].max())
print("\n Summary DataFrame:", summary_macro.shape)

print("\n Coverage Summary:")
print(summary_macro.to_string(index=False))
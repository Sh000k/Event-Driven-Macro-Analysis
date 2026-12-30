import pandas as pd

def inspect_dataset(file_path,header=0,index_col=None):
    df = pd.read_csv(file_path,header=header,index_col=index_col)

    shape_df = df.shape
    column_names = df.columns
    data_types = df.dtypes
    missing_values = df.isnull().sum()
    duplicate_rows = df.duplicated().sum()

    return df, shape_df, column_names, data_types, missing_values, duplicate_rows

market_df,market_shape, market_column, market_type,market_missing,market_duplicate = inspect_dataset("data/raw/market_data.csv",header=[0,1],index_col=0)

print("\n Market Data")
print("\n Shape:", market_shape)
print("\n Market Columns:", market_column)
print("\n Data Types:", market_type)
print("\n Missing Values:", market_missing)
print("\n Duplicate Rows:", market_duplicate)
print("\n First 5 rows of Market Data:")
print(market_df.head())

macro_df,macro_shape, macro_column, macro_type,macro_missing,macro_duplicate = inspect_dataset("data/raw/macro_data.csv")

print("\n Macro Data")
print("\n Shape:", macro_shape)
print("\n Macro Columns:", macro_column)
print("\n Data Types:", macro_type)
print("\n Missing Values:", macro_missing)
print("\n Duplicate Rows:", macro_duplicate)
print("\n First 5 rows of Macro Data:")
print(macro_df.head())

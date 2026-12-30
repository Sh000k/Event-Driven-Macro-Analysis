import pandas as pd
from itertools import combinations


def calculate_asset_returns(df, assets):

    # Copy required columns
    market_data = df[["Date"] + assets].copy()

    # Convert dates
    market_data["Date"] = pd.to_datetime(
        market_data["Date"]
    )

    # Sort chronologically
    market_data = market_data.sort_values(
        "Date"
    ).reset_index(drop=True)

    # Validate market observations
    if market_data.empty:
        raise ValueError("Market dataset is empty.")

    if market_data["Date"].isna().any():
        raise ValueError("Missing market dates detected.")

    if market_data["Date"].duplicated().any():
        raise ValueError("Duplicate market dates detected.")

    if market_data[assets].isna().any().any():
        raise ValueError("Missing asset prices detected.")

    if (market_data[assets] <= 0).any().any():
        raise ValueError("Invalid asset prices detected.")

    # Create returns DataFrame
    returns_df = market_data[["Date"]].copy()

    # Loop through financial assets
    for asset in assets:

        # Calculate daily percentage returns
        returns_df[f"{asset}_Daily_Return"] = (
            market_data[asset].pct_change(fill_method=None) * 100
        )

        # Calculate cumulative percentage returns
        returns_df[f"{asset}_Cumulative_Return"] = (
            (market_data[asset] / market_data[asset].iloc[0]) - 1
        ) * 100

    return returns_df


# ==========================================
# 2A.2 - WEEKLY AND MONTHLY RETURNS
# ==========================================

def calculate_period_returns(df, assets, frequency):

    # Define supported frequencies
    frequency_names = {
        "W-FRI": "Weekly",
        "ME": "Monthly"
    }

    # Validate requested frequency
    if frequency not in frequency_names:
        raise ValueError("Unsupported return frequency.")

    period_name = frequency_names[frequency]

    # Select and copy required columns
    market_data = df[["Date"] + assets].copy()

    # Convert dates
    market_data["Date"] = pd.to_datetime(
        market_data["Date"]
    )

    # Sort and set Date as index
    market_data = market_data.sort_values(
        "Date"
    ).set_index("Date")

    # Validate dataset
    if market_data.empty:
        raise ValueError("Market dataset is empty.")

    if market_data.index.has_duplicates:
        raise ValueError("Duplicate trading dates detected.")

    if market_data[assets].isna().any().any():
        raise ValueError("Missing asset prices detected.")

    # Preserve actual trading dates
    market_data["Last_Trading_Date"] = market_data.index

    # Resample to the requested frequency
    period_prices = market_data.resample(
        frequency
    ).last()

    # Exclude trailing periods ending beyond the sample
    period_prices = period_prices.loc[
        period_prices.index <= market_data.index.max()
    ]

    # Create returns DataFrame
    period_returns = period_prices[
        ["Last_Trading_Date"]
    ].copy()

    # Calculate percentage returns
    for asset in assets:

        period_returns[f"{asset}_{period_name}_Return"] = (
            period_prices[asset].pct_change(
                fill_method=None
            ) * 100
        )

    # Convert period-end index into a column
    period_returns.index.name = "Period_End"

    period_returns = period_returns.reset_index()

    return period_returns


# ==========================================
# 2A.3 - ANNUALISED RETURNS AND VOLATILITY
# ==========================================

def calculate_annualised_performance(
    returns_df,
    assets,
    trading_days=252
):

    data = returns_df.copy()

    # Convert and sort dates
    data["Date"] = pd.to_datetime(data["Date"])

    data = data.sort_values(
        "Date"
    ).reset_index(drop=True)

    # Calculate investment horizon
    start_date = data["Date"].min()
    end_date = data["Date"].max()

    years = (end_date - start_date).days / 365.2425

    if years <= 0:
        raise ValueError("Invalid investment horizon.")

    performance_results = []

    # Analyse each asset
    for asset in assets:

        daily_returns = data[
            f"{asset}_Daily_Return"
        ].dropna()

        cumulative_return = data[
            f"{asset}_Cumulative_Return"
        ].iloc[-1]

        # Calculate compounded annual growth rate
        cagr = (
            (1 + cumulative_return / 100) ** (1 / years)
            - 1
        ) * 100

        # Calculate average returns
        average_daily_return = daily_returns.mean()

        annualised_return = (
            average_daily_return * trading_days
        )

        # Calculate volatility
        daily_volatility = daily_returns.std()

        annualised_volatility = (
            daily_volatility * trading_days ** 0.5
        )

        # Calculate return-to-volatility ratio
        if annualised_volatility > 0:

            return_volatility_ratio = (
                annualised_return / annualised_volatility
            )

        else:
            return_volatility_ratio = float("nan")

        # Store results
        performance_results.append({
            "Asset": asset,
            "Trading_Returns": daily_returns.count(),
            "Years": years,
            "Cumulative_Return": cumulative_return,
            "CAGR": cagr,
            "Average_Daily_Return": average_daily_return,
            "Annualised_Arithmetic_Return": annualised_return,
            "Daily_Volatility": daily_volatility,
            "Annualised_Volatility": annualised_volatility,
            "Return_Volatility_Ratio": return_volatility_ratio
        })

    performance_summary = pd.DataFrame(
        performance_results
    )

    return performance_summary


# ==========================================
# 2B.1 - DESCRIPTIVE STATISTICS
# ==========================================

def calculate_descriptive_statistics(returns_df, assets):

    data = returns_df.copy()

    data["Date"] = pd.to_datetime(data["Date"])

    data = data.set_index("Date")

    statistics = []

    for asset in assets:

        daily_returns = data[
            f"{asset}_Daily_Return"
        ].dropna()

        statistics.append({
            "Asset": asset,
            "Observations": daily_returns.count(),
            "Mean": daily_returns.mean(),
            "Median": daily_returns.median(),
            "Standard_Deviation": daily_returns.std(),
            "Minimum_Return": daily_returns.min(),
            "Maximum_Return": daily_returns.max(),
            "Skewness": daily_returns.skew(),
            "Excess_Kurtosis": daily_returns.kurt(),
            "P05_Return": daily_returns.quantile(0.05),
            "P95_Return": daily_returns.quantile(0.95),
            "Positive_Days_Pct": (
                (daily_returns > 0).mean() * 100
            ),
            "Worst_Return_Date": daily_returns.idxmin(),
            "Best_Return_Date": daily_returns.idxmax()
        })

    return pd.DataFrame(statistics)

# ==========================================
# 2B.2 - ROLLING VOLATILITY
# ==========================================

def calculate_rolling_volatility(
    returns_df,
    assets,
    windows=(21, 63, 252),
    trading_days=252
):

    data = returns_df.copy()

    data = data.sort_values(
        "Date"
    ).reset_index(drop=True)

    rolling_data = data[["Date"]].copy()

    for asset in assets:

        for window in windows:

            rolling_data[f"{asset}_Volatility_{window}D"] = (
                data[f"{asset}_Daily_Return"]
                .rolling(window=window, min_periods=window)
                .std()
                * trading_days ** 0.5
            )

    return rolling_data


# ==========================================
# 2B.3 - MAXIMUM DRAWDOWN
# ==========================================

def calculate_drawdowns(returns_df, assets):

    data = returns_df.copy()

    data["Date"] = pd.to_datetime(data["Date"])

    data = data.sort_values("Date").set_index("Date")

    drawdown_data = pd.DataFrame(index=data.index)

    summary = []

    for asset in assets:

        # Convert cumulative percentage return to wealth
        wealth = (
            1 + data[f"{asset}_Cumulative_Return"] / 100
        )

        # Identify historical running peak
        running_peak = wealth.cummax()

        # Calculate drawdown percentage
        drawdown = (
            wealth / running_peak - 1
        ) * 100

        drawdown_data[f"{asset}_Drawdown"] = drawdown

        # Identify maximum drawdown
        maximum_drawdown = drawdown.min()

        trough_date = drawdown.idxmin()

        # Find peak preceding the trough
        peak_date = wealth.loc[:trough_date].idxmax()

        peak_value = wealth.loc[peak_date]

        # Find the first recovery to the previous peak
        post_trough = wealth.loc[trough_date:]

        recovery = post_trough[
            post_trough >= peak_value
        ]

        if recovery.empty:

            recovery_date = pd.NaT
            recovery_days = float("nan")

        else:

            recovery_date = recovery.index[0]

            recovery_days = (
                recovery_date - peak_date
            ).days

        summary.append({
            "Asset": asset,
            "Maximum_Drawdown": maximum_drawdown,
            "Peak_Date": peak_date,
            "Trough_Date": trough_date,
            "Recovery_Date": recovery_date,
            "Peak_To_Recovery_Days": recovery_days
        })

    drawdown_data = drawdown_data.reset_index()

    drawdown_summary = pd.DataFrame(summary)

    return drawdown_data, drawdown_summary

# ==========================================
# 2C.1 - CORRELATION MATRIX
# ==========================================

def calculate_correlation_matrix(
    returns_df,
    assets,
    frequency="Daily"
):

    # Identify relevant return columns
    return_columns = [
        f"{asset}_{frequency}_Return"
        for asset in assets
    ]

    # Select returns and remove incomplete observations
    data = returns_df[return_columns].dropna().copy()

    # Rename columns using asset names
    data.columns = assets

    # Calculate Pearson correlation
    correlation_matrix = data.corr(
        method="pearson"
    )

    # Count valid observations
    observation_count = len(data)

    return correlation_matrix, observation_count


# ==========================================
# 2C.2 - ROLLING CORRELATIONS
# ==========================================

def calculate_rolling_correlations(
    returns_df,
    assets,
    windows=(63, 252)
):

    data = returns_df.copy()

    data = data.sort_values(
        "Date"
    ).reset_index(drop=True)

    rolling_correlations = data[["Date"]].copy()

    # Generate all unique asset pairs
    asset_pairs = list(combinations(assets, 2))

    for asset_1, asset_2 in asset_pairs:

        for window in windows:

            column_name = (
                f"{asset_1}_{asset_2}_Correlation_{window}D"
            )

            rolling_correlations[column_name] = (
                data[f"{asset_1}_Daily_Return"]
                .rolling(
                    window=window,
                    min_periods=window
                )
                .corr(data[f"{asset_2}_Daily_Return"])
            )

    return rolling_correlations
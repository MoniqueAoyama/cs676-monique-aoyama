# 02_baselines.py
# Simple forecasts (baselines) for FOODS products in store CA_1,
# tested on the last 3 windows of 28 days (rolling-origin backtest).
#
# How to run (from the project_3 folder, after 01_load_data.py):
#     uv run --with duckdb --with pandas src/02_baselines.py
#
# Input:  clean.sales_daily in data/m5.duckdb
# Output: exports/baseline_results.csv
#
# The three baselines (the ML models will have to beat them):
#     naive          = each future day sells the same as the last day
#     seasonal naive = each future day sells the same as the same weekday last week
#     moving average = each future day sells the average of the last 28 days

from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

DB_PATH = "data/m5.duckdb"
STORE = "CA_1"
CATEGORY = "FOODS"
HORIZON = 28    # number of days to forecast
N_FOLDS = 3     # number of test windows


# ---------------------------------------------------------------
# Step 1: load the sales of one store and one category
# ---------------------------------------------------------------
def load_sales():
    con = duckdb.connect(DB_PATH, read_only=True)
    df = con.sql(f"""
        SELECT item_id, date, units, sell_price
        FROM clean.sales_daily
        WHERE store_id = '{STORE}' AND cat_id = '{CATEGORY}'
    """).df()
    con.close()

    # No price = product not on sale yet, so these zeros are not real.
    # They are changed to NaN (empty) and left out later.
    df.loc[df["sell_price"].isna(), "units"] = np.nan

    # One row per product, one column per day
    sales = df.pivot(index="item_id", columns="date", values="units")
    print(f"{STORE} {CATEGORY}: {sales.shape[0]} products, {sales.shape[1]} days")
    return sales


# ---------------------------------------------------------------
# Step 2: the three baselines
# ---------------------------------------------------------------
# Each one receives the past sales (products x days)
# and returns the forecast for the next 28 days (products x 28).

def naive(history):
    last_day = history[:, -1]
    forecast = np.zeros((len(history), HORIZON))
    for day in range(HORIZON):
        forecast[:, day] = last_day
    return forecast


def seasonal_naive(history):
    last_week = history[:, -7:]
    forecast = np.zeros((len(history), HORIZON))
    for day in range(HORIZON):
        forecast[:, day] = last_week[:, day % 7]   # repeats the last week
    return forecast


def moving_average(history):
    mean_28 = history[:, -28:].mean(axis=1)
    forecast = np.zeros((len(history), HORIZON))
    for day in range(HORIZON):
        forecast[:, day] = mean_28
    return forecast


# ---------------------------------------------------------------
# Step 3: how big is the error?
# ---------------------------------------------------------------
# MAE  = average error in units (per product, per day)
# RMSE = like MAE, but big errors count more
# WAPE = total error / total sales, in %
def errors(actual, forecast):
    diff = forecast - actual
    mae = np.mean(np.abs(diff))
    rmse = np.sqrt(np.mean(diff ** 2))
    wape = 100 * np.sum(np.abs(diff)) / np.sum(actual)
    return mae, rmse, wape


# ---------------------------------------------------------------
# Step 4: backtest on the last 3 windows of 28 days
# ---------------------------------------------------------------
# In each window the methods only see the days before it,
# like a planner who does not know the future.
#
#   fold 1: history ........|test|
#   fold 2: history .............|test|
#   fold 3: history ..................|test|
def backtest(sales):
    values = sales.to_numpy(dtype=float)
    dates = sales.columns
    n_days = values.shape[1]
    rows = []

    for fold in range(N_FOLDS):
        # where this test window starts
        test_start = n_days - (N_FOLDS - fold) * HORIZON
        history = values[:, :test_start]
        actual = values[:, test_start:test_start + HORIZON]

        # keep only products that were on sale in the last 28 days
        # and in the whole test window (no NaN)
        ok_history = ~np.isnan(history[:, -28:]).any(axis=1)
        ok_test = ~np.isnan(actual).any(axis=1)
        keep = ok_history & ok_test
        history = history[keep]
        actual = actual[keep]

        forecasts = {
            "naive": naive(history),
            "seasonal_naive": seasonal_naive(history),
            "moving_average_28": moving_average(history),
        }

        for method, forecast in forecasts.items():
            mae, rmse, wape = errors(actual, forecast)
            rows.append({
                "fold": fold + 1,
                "test_start": dates[test_start].date(),
                "products": len(actual),
                "method": method,
                "MAE": mae,
                "RMSE": rmse,
                "WAPE_pct": wape,
            })

    return pd.DataFrame(rows)


# ---------------------------------------------------------------
# Run and save the results
# ---------------------------------------------------------------
def main():
    sales = load_sales()
    results = backtest(sales)

    print("\n--- Error in each test window ---")
    print(results.round(3).to_string(index=False))

    print("\n--- Average of the 3 windows (lower is better) ---")
    average = results.groupby("method")[["MAE", "RMSE", "WAPE_pct"]].mean()
    print(average.sort_values("MAE").round(3))

    Path("exports").mkdir(exist_ok=True)
    results.to_csv("exports/baseline_results.csv", index=False)
    print("\nSaved: exports/baseline_results.csv")


if __name__ == "__main__":
    main()

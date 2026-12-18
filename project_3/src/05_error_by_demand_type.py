# 05_error_by_demand_type.py
# Compares the forecasts by type of demand: products that sell almost every
# day vs. products that sell only now and then (intermittent demand).
#
# Question: where is ML worth it, and where is the moving average enough?
#
# How to run (from the project_3 folder, after 04_purchase_simulation.py):
#     uv run --with duckdb --with pandas src/05_error_by_demand_type.py
#
# Input:  exports/forecasts_last_window.csv (actual sales + ML forecasts)
#         exports/simulation_items.csv      (moving average forecast + simulation)
#         clean.sales_daily in data/m5.duckdb (sales of the year before)
# Output: exports/error_by_demand_type.csv
#         exports/simulation_by_demand_type.csv
#
# Note: this uses the last test window only (Apr 25 to May 22, 2016),
# because it is the window with the purchase simulation.

from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

DB_PATH = "data/m5.duckdb"
STORE = "CA_1"
CATEGORY = "FOODS"
HISTORY_DAYS = 365   # one year before the window is used to classify products


# ---------------------------------------------------------------
# Step 1: load the forecasts and the sales of the year before
# ---------------------------------------------------------------
def load_data():
    forecasts = pd.read_csv("exports/forecasts_last_window.csv")
    items = pd.read_csv("exports/simulation_items.csv")

    # The moving average forecast is the same every day, saved in step 04
    ma = items[items["method"] == "moving_average_28"]
    ma = ma[["item_id", "avg_daily_forecast"]]
    ma = ma.rename(columns={"avg_daily_forecast": "moving_average_28"})
    forecasts = forecasts.merge(ma, on="item_id")

    # Share of days with zero sales in the year before the window
    # (only days when the product was on sale)
    window_start = forecasts["date"].min()
    con = duckdb.connect(DB_PATH, read_only=True)
    history = con.sql(f"""
        SELECT item_id,
               AVG(CASE WHEN units = 0 THEN 1 ELSE 0 END) AS zero_share
        FROM clean.sales_daily
        WHERE store_id = '{STORE}' AND cat_id = '{CATEGORY}'
          AND sell_price IS NOT NULL
          AND date >= DATE '{window_start}' - INTERVAL {HISTORY_DAYS} DAY
          AND date <  DATE '{window_start}'
        GROUP BY item_id
    """).df()
    con.close()

    return forecasts, items, history


# ---------------------------------------------------------------
# Step 2: give each product a demand type
# ---------------------------------------------------------------
# frequent     = zero sales on less than 30% of the days
# medium       = zero sales on 30% to 70% of the days
# intermittent = zero sales on more than 70% of the days
def demand_type(zero_share):
    if zero_share < 0.30:
        return "1_frequent"
    elif zero_share <= 0.70:
        return "2_medium"
    else:
        return "3_intermittent"


# Same error measures as in 02 and 03
def errors(actual, forecast):
    diff = forecast - actual
    mae = np.mean(np.abs(diff))
    rmse = np.sqrt(np.mean(diff ** 2))
    wape = 100 * np.sum(np.abs(diff)) / np.sum(actual)
    return mae, rmse, wape


# ---------------------------------------------------------------
# Step 3: forecast error for each demand type
# ---------------------------------------------------------------
def error_by_type(forecasts):
    rows = []
    methods = ["moving_average_28", "ridge", "gradient_boosting"]

    for dtype, group in forecasts.groupby("demand_type"):
        actual = group["units"].to_numpy()
        for method in methods:
            mae, rmse, wape = errors(actual, group[method].to_numpy())
            rows.append({
                "demand_type": dtype,
                "products": group["item_id"].nunique(),
                "units_sold": actual.sum(),
                "method": method,
                "MAE": mae,
                "RMSE": rmse,
                "WAPE_pct": wape,
            })

    return pd.DataFrame(rows)


# ---------------------------------------------------------------
# Step 4: purchase simulation results for each demand type
# ---------------------------------------------------------------
def simulation_by_type(items):
    table = items.groupby(["demand_type", "method"]).agg(
        products=("item_id", "count"),
        demand=("demand", "sum"),
        lost=("lost", "sum"),
        stockout_days=("stockout_days", "sum"),
        avg_stock_units=("avg_stock", "sum"),
        total_cost=("total_cost", "sum"),
    )
    table["fill_rate_pct"] = 100 * (table["demand"] - table["lost"]) / table["demand"]
    return table.reset_index()


def main():
    forecasts, items, history = load_data()

    # Add the demand type to both tables
    history["demand_type"] = history["zero_share"].apply(demand_type)
    types = history[["item_id", "demand_type"]]
    forecasts = forecasts.merge(types, on="item_id")
    items = items.merge(types, on="item_id")

    print("--- Number of products by demand type ---")
    print(types["demand_type"].value_counts().sort_index().to_string())

    errors_table = error_by_type(forecasts)
    print("\n--- Forecast error by demand type (lower is better) ---")
    print(errors_table.round(3).to_string(index=False))

    simulation_table = simulation_by_type(items)
    print("\n--- Purchase simulation by demand type ---")
    print(simulation_table.round(1).to_string(index=False))

    Path("exports").mkdir(exist_ok=True)
    errors_table.to_csv("exports/error_by_demand_type.csv", index=False)
    simulation_table.to_csv("exports/simulation_by_demand_type.csv", index=False)
    print("\nSaved: exports/error_by_demand_type.csv and exports/simulation_by_demand_type.csv")


if __name__ == "__main__":
    main()

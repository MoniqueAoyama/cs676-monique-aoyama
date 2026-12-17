# 04_purchase_simulation.py
# Turns the forecasts into purchase orders and simulates 28 days of
# inventory for each FOODS product in store CA_1 (last test window).
#
# Question: does a better forecast lead to better purchases?
# The same ordering rule is used with two forecasts:
#     moving_average_28  = best baseline (lowest MAE)
#     gradient_boosting  = best ML model (lowest RMSE)
#
# How to run (from the project_3 folder, after 03_ml_models.py):
#     uv run --with duckdb --with pandas src/04_purchase_simulation.py
#
# Input:  exports/forecasts_last_window.csv (from 03_ml_models.py)
#         clean.sales_daily in data/m5.duckdb (sales before the window)
# Output: exports/simulation_summary.csv (one row per forecast method)
#         exports/simulation_items.csv   (one row per product and method)
#
# The data has no inventory or supplier information, so these values
# are ASSUMED (they can be changed below to test other scenarios).

from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

DB_PATH = "data/m5.duckdb"
STORE = "CA_1"
CATEGORY = "FOODS"

# --- Assumptions (not in the data) ---
LEAD_TIME = 3          # days between placing an order and receiving it
REVIEW_DAYS = 7        # the buyer places orders once a week
Z = 1.65               # safety stock for about 95% service level
HOLDING_RATE = 0.25    # holding cost per year, as a share of the price
LOST_MARGIN = 0.30     # profit lost for each unit that could not be sold


# ---------------------------------------------------------------
# Step 1: load the forecasts and the sales before the window
# ---------------------------------------------------------------
def load_data():
    forecasts = pd.read_csv("exports/forecasts_last_window.csv", parse_dates=["date"])
    window_start = forecasts["date"].min()

    # Mean and standard deviation of the last 28 days before the window.
    # The mean is the moving_average_28 forecast.
    # The standard deviation is used for the safety stock.
    con = duckdb.connect(DB_PATH, read_only=True)
    history = con.sql(f"""
        SELECT item_id,
               AVG(units)         AS moving_average_28,
               STDDEV_SAMP(units) AS std_28
        FROM clean.sales_daily
        WHERE store_id = '{STORE}' AND cat_id = '{CATEGORY}'
          AND date >= DATE '{window_start.date()}' - INTERVAL 28 DAY
          AND date <  DATE '{window_start.date()}'
        GROUP BY item_id
    """).df()
    con.close()

    data = forecasts.merge(history, on="item_id")
    print(f"Window: {window_start.date()} to {data['date'].max().date()}, "
          f"{data['item_id'].nunique()} products")
    return data


# ---------------------------------------------------------------
# Step 2: simulate one product for 28 days
# ---------------------------------------------------------------
# Ordering rule (order-up-to level), checked every REVIEW_DAYS:
#     target = forecast for the next (REVIEW_DAYS + LEAD_TIME) days + safety stock
#     order  = target - stock on hand - orders not received yet
# Each day: receive orders, sell what the stock allows, count lost sales.
def simulate_product(forecast, demand, safety_stock):
    days = len(demand)
    cover_days = REVIEW_DAYS + LEAD_TIME

    # Start with enough stock for the lead time plus the safety stock
    stock = round(forecast[:LEAD_TIME].sum() + safety_stock)
    arrivals = np.zeros(days + LEAD_TIME + 1)   # units arriving on each day

    sold_total = 0
    lost_total = 0
    stockout_days = 0
    stock_each_day = []
    orders = 0
    ordered_units = 0

    for day in range(days):
        # 1) receive the orders that arrive today
        stock = stock + arrivals[day]

        # 2) once a week, place an order
        if day % REVIEW_DAYS == 0:
            next_days = forecast[day:day + cover_days]
            expected = next_days.mean() * cover_days
            target = expected + safety_stock
            on_order = arrivals[day + 1:].sum()
            order = round(target - stock - on_order)
            if order > 0:
                arrivals[day + LEAD_TIME] += order
                orders += 1
                ordered_units += order

        # 3) sell
        sold = min(stock, demand[day])
        lost = demand[day] - sold
        stock = stock - sold

        sold_total += sold
        lost_total += lost
        if lost > 0:
            stockout_days += 1
        stock_each_day.append(stock)

    return {
        "demand": demand.sum(),
        "sold": sold_total,
        "lost": lost_total,
        "stockout_days": stockout_days,
        "avg_stock": np.mean(stock_each_day),
        "orders": orders,
        "ordered_units": ordered_units,
    }


# ---------------------------------------------------------------
# Step 3: run the simulation for every product and both forecasts
# ---------------------------------------------------------------
def run_simulation(data):
    rows = []

    for item_id, item in data.groupby("item_id"):
        item = item.sort_values("date")
        demand = item["units"].to_numpy()
        price = item["sell_price"].mean()

        # Same safety stock for both methods, so only the forecast changes
        std_28 = item["std_28"].iloc[0]
        safety_stock = Z * std_28 * np.sqrt(REVIEW_DAYS + LEAD_TIME)

        methods = {
            "moving_average_28": item["moving_average_28"].to_numpy(),
            "gradient_boosting": item["gradient_boosting"].to_numpy(),
        }

        for method, forecast in methods.items():
            result = simulate_product(forecast, demand, safety_stock)

            # Costs in dollars
            holding_cost = result["avg_stock"] * price * HOLDING_RATE / 365 * len(demand)
            lost_cost = result["lost"] * price * LOST_MARGIN

            row = {"item_id": item_id, "method": method, "price": price}
            row["avg_daily_forecast"] = forecast.mean()   # used by the app
            row.update(result)
            row["holding_cost"] = holding_cost
            row["lost_sales_cost"] = lost_cost
            row["total_cost"] = holding_cost + lost_cost
            rows.append(row)

    return pd.DataFrame(rows)


# ---------------------------------------------------------------
# Step 4: summary for each method
# ---------------------------------------------------------------
def summarize(items):
    summary = items.groupby("method").agg(
        demand=("demand", "sum"),
        sold=("sold", "sum"),
        lost=("lost", "sum"),
        stockout_days=("stockout_days", "sum"),
        avg_stock_units=("avg_stock", "sum"),
        holding_cost=("holding_cost", "sum"),
        lost_sales_cost=("lost_sales_cost", "sum"),
        total_cost=("total_cost", "sum"),
    )
    # Fill rate = share of the demand that was served
    summary["fill_rate_pct"] = 100 * summary["sold"] / summary["demand"]
    return summary


def main():
    data = load_data()
    items = run_simulation(data)
    summary = summarize(items)

    print("\n--- Results of the 28-day simulation (all products) ---")
    print(summary.round(1).T.to_string())

    Path("exports").mkdir(exist_ok=True)
    summary.to_csv("exports/simulation_summary.csv")
    items.to_csv("exports/simulation_items.csv", index=False)
    print("\nSaved: exports/simulation_summary.csv and exports/simulation_items.csv")


if __name__ == "__main__":
    main()

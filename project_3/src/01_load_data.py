# 01_load_data.py
# Loads the M5 (Walmart) files into a DuckDB database and runs some first checks.
#
# How to run (from the project_3 folder):
#     uv run --with duckdb src/01_load_data.py
#
# Input:  CSV files from Kaggle in data/raw/
# Output: database data/m5.duckdb with two layers
#     raw   = the CSV files as they are
#     clean = sales in long format (one row per product, store and day)

from pathlib import Path

import duckdb

# Folder with the Kaggle files and path of the database
RAW_FOLDER = Path("data/raw")
DB_PATH = "data/m5.duckdb"

# Files used in the project (table name: file name)
FILES = {
    "calendar": "calendar.csv",
    "sales": "sales_train_evaluation.csv",
    "prices": "sell_prices.csv",
}


# ---------------------------------------------------------------
# Step 1: copy the CSV files into the database (no changes)
# ---------------------------------------------------------------
def load_raw(con):
    con.sql("CREATE SCHEMA IF NOT EXISTS raw")

    for table, file_name in FILES.items():
        path = RAW_FOLDER / file_name
        con.sql(f"CREATE OR REPLACE TABLE raw.{table} AS SELECT * FROM read_csv('{path}')")

        # Show how many rows each table has
        rows = con.sql(f"SELECT COUNT(*) FROM raw.{table}").fetchall()[0][0]
        print(f"raw.{table}: {rows:,} rows")


# ---------------------------------------------------------------
# Step 2: build the daily sales table
# ---------------------------------------------------------------
# The sales file has one column per day (d_1, d_2, ..., d_1941).
# UNPIVOT turns these columns into rows: one row per product, store and day.
# Then the calendar adds the real date, events and SNAP days,
# and the prices table adds the price of that week.
# A missing price means the product was not on sale yet in that store.
def build_sales_daily(con):
    con.sql("CREATE SCHEMA IF NOT EXISTS clean")

    con.sql("""
        CREATE OR REPLACE TABLE clean.sales_daily AS

        -- wide to long: one row per product, store and day
        WITH sales_long AS (
            UNPIVOT raw.sales
            ON COLUMNS('^d_[0-9]+$')
            INTO NAME d VALUE units
        )

        SELECT
            s.item_id,
            s.dept_id,
            s.cat_id,
            s.store_id,
            s.state_id,
            c.date,
            c.wm_yr_wk,          -- Walmart week (used to join the prices)
            c.weekday,
            s.units,             -- units sold that day
            p.sell_price,
            c.event_name_1,      -- holiday or event (empty on normal days)
            c.event_type_1,

            -- SNAP (food stamps) day only for the state of the store
            CASE s.state_id
                WHEN 'CA' THEN c.snap_CA
                WHEN 'TX' THEN c.snap_TX
                WHEN 'WI' THEN c.snap_WI
            END AS snap

        FROM sales_long AS s
        JOIN raw.calendar AS c
            ON s.d = c.d
        LEFT JOIN raw.prices AS p          -- LEFT JOIN keeps days with no price
            ON  p.store_id = s.store_id
            AND p.item_id  = s.item_id
            AND p.wm_yr_wk = c.wm_yr_wk
    """)

    rows = con.sql("SELECT COUNT(*) FROM clean.sales_daily").fetchall()[0][0]
    print(f"clean.sales_daily: {rows:,} rows")


# ---------------------------------------------------------------
# Step 3: first checks on the data
# ---------------------------------------------------------------
def run_checks(con):

    # Which period does the data cover?
    print("\n--- Date range ---")
    con.sql("""
        SELECT MIN(date) AS first_day,
               MAX(date) AS last_day,
               COUNT(DISTINCT date) AS days
        FROM clean.sales_daily
    """).show()

    # How many states, stores, categories and products?
    print("--- Size of the data ---")
    con.sql("""
        SELECT COUNT(DISTINCT state_id) AS states,
               COUNT(DISTINCT store_id) AS stores,
               COUNT(DISTINCT cat_id)   AS categories,
               COUNT(DISTINCT dept_id)  AS departments,
               COUNT(DISTINCT item_id)  AS products
        FROM clean.sales_daily
    """).show()

    # Which category sells the most?
    print("--- Units sold by category ---")
    con.sql("""
        SELECT cat_id,
               SUM(units) AS units,
               ROUND(100 * SUM(units) / SUM(SUM(units)) OVER (), 1) AS pct_units
        FROM clean.sales_daily
        GROUP BY cat_id
        ORDER BY units DESC
    """).show()

    # How many days have zero sales?
    # Many zeros make the forecast harder (intermittent demand).
    # Days with no price are days when the product was not on sale yet.
    print("--- Days with zero sales (%) ---")
    con.sql("""
        SELECT
            ROUND(100 * AVG(CASE WHEN units = 0 THEN 1 ELSE 0 END), 1)
                AS zero_all_days,
            ROUND(100 * AVG(CASE WHEN units = 0 THEN 1 ELSE 0 END)
                  FILTER (WHERE sell_price IS NOT NULL), 1)
                AS zero_when_on_sale,
            ROUND(100 * AVG(CASE WHEN sell_price IS NULL THEN 1 ELSE 0 END), 1)
                AS not_on_sale_yet
        FROM clean.sales_daily
    """).show()


# ---------------------------------------------------------------
# Run the three steps
# ---------------------------------------------------------------
def main():
    con = duckdb.connect(DB_PATH)
    load_raw(con)
    build_sales_daily(con)
    run_checks(con)
    con.close()


if __name__ == "__main__":
    main()

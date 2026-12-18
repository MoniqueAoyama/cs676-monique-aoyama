# 06_make_charts.py
# Makes the charts for the README from the results in exports/.
#
# How to run (from the project_3 folder, after 05_error_by_demand_type.py):
#     uv run --with-requirements requirements.txt src/06_make_charts.py
#
# Input:  exports/baseline_results.csv, exports/ml_results.csv,
#         exports/simulation_summary.csv, exports/error_by_demand_type.csv,
#         exports/simulation_by_demand_type.csv
# Output: reports/forecast_error.png
#         reports/purchase_simulation.png
#         reports/error_by_demand_type.png

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

# Same color for the same method in every chart
COLORS = {
    "gradient_boosting": "#257de0",   # blue
    "moving_average_28": "#f47230",   # orange
    "ridge": "#00b894",               # aqua
}
OTHER_COLOR = "#b3b3b3"   # gray for the other methods
TEXT_COLOR = "#333333"
GRID_COLOR = "#e6e6e6"

# Short names for the labels
NAMES = {
    "gradient_boosting": "Gradient boosting",
    "moving_average_28": "Moving average 28",
    "ridge": "Ridge",
    "lasso": "Lasso",
    "seasonal_naive": "Seasonal naive",
    "naive": "Naive",
}


# Simple, clean style for all charts
def clean_axis(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(GRID_COLOR)
    ax.spines["bottom"].set_color(GRID_COLOR)
    ax.tick_params(colors=TEXT_COLOR, labelsize=9)
    ax.set_axisbelow(True)


# ---------------------------------------------------------------
# Chart 1: forecast error of all methods (MAE and RMSE)
# ---------------------------------------------------------------
# Two small charts side by side, because MAE and RMSE do not agree:
# the moving average has the lowest MAE, gradient boosting the lowest RMSE.
def chart_forecast_error():
    baselines = pd.read_csv("exports/baseline_results.csv")
    ml = pd.read_csv("exports/ml_results.csv")
    errors = pd.concat([baselines, ml]).groupby("method")[["MAE", "RMSE"]].mean()

    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    for ax, measure in zip(axes, ["MAE", "RMSE"]):
        table = errors.sort_values(measure, ascending=False)   # best at the top
        labels = [NAMES[m] for m in table.index]
        colors = [COLORS.get(m, OTHER_COLOR) for m in table.index]

        bars = ax.barh(labels, table[measure], color=colors, height=0.6)
        ax.bar_label(bars, fmt="%.3f", padding=3, fontsize=9, color=TEXT_COLOR)
        ax.set_title(f"{measure} (lower is better)", fontsize=11, color=TEXT_COLOR, loc="left")
        ax.grid(axis="x", color=GRID_COLOR)
        ax.set_xlim(0, table[measure].max() * 1.2)
        clean_axis(ax)

    fig.suptitle("Forecast error, average of 3 test windows (FOODS, store CA_1)",
                 fontsize=12, color=TEXT_COLOR, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig("reports/forecast_error.png", dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------
# Chart 2: purchase simulation, moving average vs gradient boosting
# ---------------------------------------------------------------
# Four small charts, one per measure, because each has a different unit.
def chart_simulation():
    summary = pd.read_csv("exports/simulation_summary.csv").set_index("method")
    methods = ["moving_average_28", "gradient_boosting"]
    measures = [
        ("stockout_days", "Stockout days (product x day)", "{:,.0f}"),
        ("lost", "Lost sales (units)", "{:,.0f}"),
        ("avg_stock_units", "Average stock (units)", "{:,.0f}"),
        ("total_cost", "Total cost ($)", "${:,.0f}"),
    ]

    fig, axes = plt.subplots(1, 4, figsize=(12, 3.6))
    for ax, (column, title, fmt) in zip(axes, measures):
        values = [summary.loc[m, column] for m in methods]
        labels = ["Moving\naverage 28", "Gradient\nboosting"]
        colors = [COLORS[m] for m in methods]

        bars = ax.bar(labels, values, color=colors, width=0.55)
        ax.bar_label(bars, labels=[fmt.format(v) for v in values],
                     padding=3, fontsize=9, color=TEXT_COLOR)
        ax.set_title(title, fontsize=10, color=TEXT_COLOR, loc="left")
        ax.set_ylim(0, max(values) * 1.18)
        ax.grid(axis="y", color=GRID_COLOR)
        clean_axis(ax)

    fig.suptitle("28-day purchase simulation, same ordering rule (lower is better)",
                 fontsize=12, color=TEXT_COLOR, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig("reports/purchase_simulation.png", dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------
# Chart 3: results by demand type
# ---------------------------------------------------------------
# Left: forecast error (MAE). Right: fill rate in the purchase simulation.
# Two charts because the units are different.
def chart_demand_type():
    errors = pd.read_csv("exports/error_by_demand_type.csv")
    simulation = pd.read_csv("exports/simulation_by_demand_type.csv")
    types = sorted(errors["demand_type"].unique())

    # Labels like "frequent (345 products)"
    labels = []
    for t in types:
        products = errors[errors["demand_type"] == t]["products"].iloc[0]
        labels.append(f"{t[2:]}\n({products} products)")

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))

    # Left chart: MAE of three methods
    ax = axes[0]
    methods = ["moving_average_28", "ridge", "gradient_boosting"]
    width = 0.25
    for i, method in enumerate(methods):
        rows = errors[errors["method"] == method].set_index("demand_type")
        values = [rows.loc[t, "MAE"] for t in types]
        positions = [x + (i - 1) * width for x in range(len(types))]
        bars = ax.bar(positions, values, width=width - 0.03,
                      color=COLORS[method], label=NAMES[method])
        ax.bar_label(bars, fmt="%.2f", padding=2, fontsize=8, color=TEXT_COLOR)
    ax.set_xticks(range(len(types)))
    ax.set_xticklabels(labels)
    ax.set_title("Forecast error, MAE in units (lower is better)",
                 fontsize=11, color=TEXT_COLOR, loc="left")
    ax.legend(frameon=False, fontsize=9)
    ax.grid(axis="y", color=GRID_COLOR)
    clean_axis(ax)

    # Right chart: fill rate of the two methods used in the simulation
    ax = axes[1]
    methods = ["moving_average_28", "gradient_boosting"]
    width = 0.35
    for i, method in enumerate(methods):
        rows = simulation[simulation["method"] == method].set_index("demand_type")
        values = [rows.loc[t, "fill_rate_pct"] for t in types]
        positions = [x + (i - 0.5) * width for x in range(len(types))]
        bars = ax.bar(positions, values, width=width - 0.03,
                      color=COLORS[method], label=NAMES[method])
        ax.bar_label(bars, fmt="%.1f%%", padding=2, fontsize=8, color=TEXT_COLOR)
    ax.set_xticks(range(len(types)))
    ax.set_xticklabels(labels)
    ax.set_ylim(0, 125)   # extra space at the top for the legend
    ax.set_title("Fill rate in the purchase simulation, % (higher is better)",
                 fontsize=11, color=TEXT_COLOR, loc="left")
    ax.legend(frameon=False, fontsize=9, loc="upper right", ncol=2)
    ax.grid(axis="y", color=GRID_COLOR)
    clean_axis(ax)

    fig.suptitle("Results by demand type, last test window (Apr 25 to May 22, 2016)",
                 fontsize=12, color=TEXT_COLOR, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig("reports/error_by_demand_type.png", dpi=150)
    plt.close(fig)


def main():
    Path("reports").mkdir(exist_ok=True)
    chart_forecast_error()
    chart_simulation()
    chart_demand_type()
    print("Saved: reports/forecast_error.png, reports/purchase_simulation.png")
    print("       and reports/error_by_demand_type.png")


if __name__ == "__main__":
    main()

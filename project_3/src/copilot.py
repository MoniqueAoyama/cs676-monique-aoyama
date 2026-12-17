# copilot.py
# AI copilot for the buyer: Claude answers planning questions using the
# results of this project (the CSV files in exports/).
#
# Claude cannot read the files by itself. It calls small Python functions
# (tools) that read the results and send back only the numbers it needs.
# This way the answers come from the real results, not from guesses.
#
# Needs an Anthropic API key in a .env file in the project_3 folder:
#     ANTHROPIC_API_KEY=...
#
# Quick test in the terminal (from the project_3 folder):
#     uv run --with-requirements requirements.txt src/copilot.py

import json

import pandas as pd
from anthropic import Anthropic
from dotenv import load_dotenv

load_dotenv()   # reads the API key from the .env file

MODEL = "claude-haiku-5-5"   # small and cheap model, enough for this task
MAX_STEPS = 5                # max number of tool calls for one question


# ---------------------------------------------------------------
# Step 1: load the results of steps 02, 03 and 04
# ---------------------------------------------------------------
def load_results():
    baselines = pd.read_csv("exports/baseline_results.csv")
    ml = pd.read_csv("exports/ml_results.csv")
    return {
        "errors": pd.concat([baselines, ml]),
        "drivers": pd.read_csv("exports/ridge_coefficients.csv"),
        "forecasts": pd.read_csv("exports/forecasts_last_window.csv"),
        "items": pd.read_csv("exports/simulation_items.csv"),
        "summary": pd.read_csv("exports/simulation_summary.csv"),
    }


RESULTS = load_results()


# ---------------------------------------------------------------
# Step 2: the tools (functions that Claude can call)
# ---------------------------------------------------------------
def get_overview():
    """Forecast errors of all methods and the simulation summary."""
    errors = RESULTS["errors"].groupby("method")[["MAE", "RMSE", "WAPE_pct"]].mean()
    summary = RESULTS["summary"].set_index("method")
    # to_dict turns a table into a dictionary, so it can be sent to Claude as text
    return {
        "forecast_errors_avg_3_windows": errors.round(3).to_dict(orient="index"),
        "simulation_28_days": summary.round(1).to_dict(orient="index"),
        "assumptions": "lead time 3 days, weekly orders, safety stock for 95% service, "
                       "holding cost 25% per year, lost sale = 30% of the price",
    }


def top_stockouts(method, n=10):
    """Products with the most lost units in the simulation."""
    items = RESULTS["items"]
    rows = items[items["method"] == method]
    rows = rows.sort_values("lost", ascending=False).head(n)
    columns = ["item_id", "price", "demand", "lost", "stockout_days", "lost_sales_cost"]
    return rows[columns].round(2).to_dict(orient="records")


def product_details(item_id):
    """Simulation results and 28-day totals for one product."""
    items = RESULTS["items"]
    rows = items[items["item_id"] == item_id]
    if len(rows) == 0:
        return {"error": f"Product {item_id} not found"}

    forecasts = RESULTS["forecasts"]
    product = forecasts[forecasts["item_id"] == item_id]
    return {
        "simulation_by_method": rows.round(2).to_dict(orient="records"),
        "actual_units_28_days": float(product["units"].sum()),
        "gradient_boosting_forecast_28_days": round(float(product["gradient_boosting"].sum()), 1),
    }


def demand_drivers():
    """Ridge coefficients: what moves demand (bigger = stronger effect)."""
    return RESULTS["drivers"].round(3).to_dict(orient="records")


# Description of each tool, so Claude knows when to use it.
# This format (name, description, input_schema) is required by the Anthropic API.
# input_schema lists the inputs of the function (empty = no inputs).
TOOLS = [
    {
        "name": "get_overview",
        "description": "Forecast errors (MAE, RMSE, WAPE) of all methods and the "
                       "28-day purchase simulation results for each method.",
        "input_schema": {"type": "object", "properties": {}},
    },
    {
        "name": "top_stockouts",
        "description": "Products with the most lost sales (units) in the simulation.",
        "input_schema": {
            "type": "object",
            "properties": {
                "method": {"type": "string",
                           "enum": ["gradient_boosting", "moving_average_28"]},
                "n": {"type": "integer", "description": "how many products"},
            },
            "required": ["method"],
        },
    },
    {
        "name": "product_details",
        "description": "Simulation results and 28-day totals for one product, "
                       "for example FOODS_3_090.",
        "input_schema": {
            "type": "object",
            "properties": {"item_id": {"type": "string"}},
            "required": ["item_id"],
        },
    },
    {
        "name": "demand_drivers",
        "description": "Ridge regression coefficients that show what drives demand "
                       "(past sales, weekday, price, SNAP days, events).",
        "input_schema": {"type": "object", "properties": {}},
    },
]


# Runs the Python function that Claude asked for
def run_tool(name, tool_input):
    if name == "get_overview":
        return get_overview()
    elif name == "top_stockouts":
        return top_stockouts(tool_input["method"], tool_input.get("n", 10))
    elif name == "product_details":
        return product_details(tool_input["item_id"])
    elif name == "demand_drivers":
        return demand_drivers()
    else:
        return {"error": f"Unknown tool {name}"}


# ---------------------------------------------------------------
# Step 3: ask Claude (with the tools)
# ---------------------------------------------------------------
SYSTEM_PROMPT = """You are a planning copilot for a buyer at Walmart store CA_1
(FOODS category, M5 data). The planning period is Apr 25 to May 22, 2016.
Two forecasts were compared: moving_average_28 and gradient_boosting.
Always use the tools to get numbers. Never make up numbers.
If the tools do not have the answer, say so.
Answer in short, simple sentences, like a planner talking to a buyer."""


def ask_copilot(messages):
    """messages = the conversation so far (the last one is the user question).
    Returns the answer text. The messages list is updated in place."""
    client = Anthropic()   # uses the ANTHROPIC_API_KEY from the .env file

    # Loop: Claude may ask for tools several times before the final answer
    for step in range(MAX_STEPS):
        response = client.messages.create(
            model=MODEL,
            max_tokens=1000,
            system=SYSTEM_PROMPT,
            tools=TOOLS,
            messages=messages,
        )
        # Save Claude's reply in the conversation
        messages.append({"role": "assistant", "content": response.content})

        # No tool needed: this is the final answer
        if response.stop_reason != "tool_use":
            answer = ""
            for block in response.content:
                if block.type == "text":
                    answer += block.text
            return answer

        # Claude asked for one or more tools: run them and send the results back
        tool_results = []
        for block in response.content:
            if block.type == "tool_use":
                result = run_tool(block.name, block.input)
                tool_results.append({
                    "type": "tool_result",
                    "tool_use_id": block.id,
                    "content": json.dumps(result, default=str),   # result as text
                })
        # The tool results go back to Claude, then the loop asks Claude again
        messages.append({"role": "user", "content": tool_results})

    return "Sorry, the question needed too many steps. Please try a simpler question."


# Quick test without the app
if __name__ == "__main__":
    question = "Which forecast should the buyer use, and why?"
    print("Question:", question)
    print("Answer:", ask_copilot([{"role": "user", "content": question}]))

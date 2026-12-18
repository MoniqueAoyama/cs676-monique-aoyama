# app.py
# Streamlit app for the AI Supply Planning Copilot.
#
# How to run (from the project_3 folder):
#     uv run --with-requirements requirements.txt streamlit run app.py
#
# The app only reads the CSV files in exports/ (results of steps 02 to 04),
# so it works without the big DuckDB database.

import pandas as pd
import streamlit as st

from src.copilot import RESULTS, ask_copilot

st.set_page_config(page_title="AI Supply Planning Copilot", layout="wide")
st.title("AI Supply Planning Copilot")
st.caption("Walmart M5 data · store CA_1 · FOODS · planning period Apr 25 to May 22, 2016")


# ---------------------------------------------------------------
# Part 1: overview of the results
# ---------------------------------------------------------------
st.header("1. Overview")

summary = RESULTS["summary"].set_index("method")
ml = summary.loc["gradient_boosting"]     # results with the ML forecast
ma = summary.loc["moving_average_28"]     # results with the moving average

# Four boxes side by side. The small number under each box is the
# difference to the moving average (green = better, red = worse).
col1, col2, col3, col4 = st.columns(4)
col1.metric("Fill rate (ML)", f"{ml['fill_rate_pct']:.1f}%",
            f"{ml['fill_rate_pct'] - ma['fill_rate_pct']:+.1f} vs moving average")
col2.metric("Stockout days (ML)", f"{ml['stockout_days']:,.0f}",
            f"{ml['stockout_days'] - ma['stockout_days']:+,.0f} vs moving average",
            delta_color="inverse")
col3.metric("Average stock (ML, units)", f"{ml['avg_stock_units']:,.0f}",
            f"{ml['avg_stock_units'] - ma['avg_stock_units']:+,.0f} vs moving average",
            delta_color="inverse")
col4.metric("Total cost (ML)", f"${ml['total_cost']:,.0f}",
            f"{ml['total_cost'] - ma['total_cost']:+,.0f} vs moving average",
            delta_color="inverse")

st.subheader("Forecast error (average of 3 test windows, lower is better)")
errors = RESULTS["errors"].groupby("method")[["MAE", "RMSE", "WAPE_pct"]].mean()
st.dataframe(errors.sort_values("MAE").round(3))


# ---------------------------------------------------------------
# Part 2: one product
# ---------------------------------------------------------------
st.header("2. Product view")

items = RESULTS["items"]
# Products sorted by lost units (ML), so the problem products come first
ml_items = items[items["method"] == "gradient_boosting"].sort_values("lost", ascending=False)
item_id = st.selectbox("Product (sorted by lost sales)", ml_items["item_id"])

# Daily chart: actual sales vs the two forecasts
forecasts = RESULTS["forecasts"]
product = forecasts[forecasts["item_id"] == item_id].copy()
product_items = items[items["item_id"] == item_id].set_index("method")
# The moving average is the same number every day (a flat line)
product["moving_average_28"] = product_items.loc["moving_average_28", "avg_daily_forecast"]

chart = product.set_index("date")[["units", "gradient_boosting", "moving_average_28"]]
chart = chart.rename(columns={"units": "actual sales"})
st.line_chart(chart)

columns = ["price", "demand", "sold", "lost", "stockout_days", "avg_stock",
           "orders", "ordered_units", "total_cost"]
st.dataframe(product_items[columns].round(2))


# ---------------------------------------------------------------
# Part 3: chat with the copilot
# ---------------------------------------------------------------
st.header("3. Ask the copilot")
st.caption("Examples: Which products lost the most sales? · "
           "Which forecast should the buyer use? · What drives demand?")

# Streamlit runs the whole file again after every click.
# st.session_state keeps the conversation between these runs.
if "messages" not in st.session_state:
    st.session_state.messages = []   # full conversation sent to Claude
    st.session_state.chat = []       # only the text shown on the screen


# Streamlit reads "$...$" as a math formula, so the "$" signs are escaped
def show_text(text):
    st.markdown(text.replace("$", "\\$"))


for role, text in st.session_state.chat:
    with st.chat_message(role):
        show_text(text)

question = st.chat_input("Ask a question about the plan")
if question:   # runs only when the user sends a question
    with st.chat_message("user"):
        show_text(question)
    st.session_state.chat.append(("user", question))
    before = len(st.session_state.messages)   # to undo this question if it fails
    st.session_state.messages.append({"role": "user", "content": question})

    with st.chat_message("assistant"):
        with st.spinner("Checking the results..."):
            try:
                answer = ask_copilot(st.session_state.messages)
            except Exception as error:
                answer = f"The copilot could not answer: {error}"
                st.session_state.messages = st.session_state.messages[:before]
        show_text(answer)
    st.session_state.chat.append(("assistant", answer))

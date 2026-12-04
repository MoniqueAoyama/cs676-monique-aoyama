# AI Supply Planning Copilot

**Demand forecasting and purchase planning for retail with machine learning and AI**

CS676 Algorithms for Data Science · Project 3 Proposal · Monique Aoyama

## Description

Retail planners and buyers decide every day how much of each product to order. Ordering too much ties up cash and space, and ordering too little leads to empty shelves and lost sales. This project builds an end-to-end system that forecasts daily demand for each product with machine learning, turns the forecast into purchase suggestions, and adds an AI assistant that helps the planner understand the results and decide what to order.

## Motivation

Before the MS in Data Science, the author worked in inventory control at a craft brewery, forecasting seasonal demand, planning purchases with an MRP model and comparing suppliers, all in Excel with 22 months of data. This project takes the same planning questions to a much larger scale, with machine learning for the forecast and an AI assistant for the decisions.

## Objectives

1. Forecast daily demand for each product and store for the next 28 days.
2. Compare simple forecasting methods with machine learning models and find where ML is worth the extra complexity.
3. Identify what drives demand (price, events, SNAP days, day of the week).
4. Turn the forecasts into purchase suggestions (how much to order and when) and measure stockouts and excess inventory through simulation.
5. Build an AI copilot that answers planner questions using the real results, such as "Which products may run out next week?"

## Data

[M5 Forecasting](https://www.kaggle.com/competitions/m5-forecasting-accuracy) (Walmart, Kaggle): daily unit sales for 3,049 products in 10 stores across 3 US states, from 2011 to 2016, with weekly prices and a calendar of events and SNAP days. In long format, the sales table has about 59 million rows. The analysis may start with one category (FOODS) or one state to keep it manageable on a laptop.

## Approach

| Step | What | Course concepts |
| --- | --- | --- |
| 1. Data | Load the files into DuckDB, reshape to one row per product, store and day, run data checks | — |
| 2. Forecast | Baselines (naive, seasonal naive, moving average), then Ridge/Lasso and tree-based models (random forest, LightGBM) with lag, rolling mean, price and calendar features | Linear regression, regularization, tree-based methods |
| 3. Evaluation | Rolling-origin backtest (time-based cross validation), error by type of demand (smooth vs. intermittent) | Cross validation, model selection |
| 4. Purchase planning | Order quantity and reorder point per product, then a 28-day simulation comparing stockouts and excess stock for each forecast | — |
| 5. AI copilot | Claude with tool use that queries the results in DuckDB and answers planner questions, inside a simple Streamlit app | LLMs, agentic AI |

## Tools

Python, SQL, DuckDB, pandas, scikit-learn, LightGBM, Claude API, Streamlit, Git/GitHub

## Expected outcomes

- A working pipeline from raw data to purchase suggestions
- A comparison of simple and ML forecasts, with the main drivers of demand
- Simulation results showing how forecast accuracy affects stockouts and excess inventory
- An AI copilot app that answers planning questions based on the data

## Limitations

The dataset has sales, prices and events, but no inventory or supplier data. Lead time, minimum order quantity and ordering cost will be assumed and tested in a few scenarios.

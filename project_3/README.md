# AI Supply Planning Copilot

Demand forecasting and purchase planning for retail with machine learning and AI.

CS676 Algorithms for Data Science · Project 3 · Monique Aoyama

## 1. Project summary

Store buyers need to decide how much of each product to order. If they order too much, products stay on the shelf. If they order too little, products run out and sales are lost.

This project uses real Walmart sales data to:

1. Forecast daily sales for each product (simple methods and machine learning).
2. Use the forecasts to place orders and simulate 28 days of inventory.
3. Build an AI copilot (Claude) that answers questions about the results, inside a Streamlit app.

```mermaid
flowchart LR
    A[Kaggle M5 data] --> B[DuckDB]
    B --> C[Forecasts]
    C --> D[Purchase simulation]
    D --> E[Results in exports/]
    E --> F[AI copilot]
    F --> G[Streamlit app]
```

## 2. Why this project

Before the MS in Data Science, the author worked in inventory control at a craft brewery: forecasting demand, planning purchases with an MRP model and comparing suppliers, all in Excel with 22 months of data. This project does the same kind of planning with much more data, machine learning and AI.

## 3. Data

- Source: [M5 Forecasting on Kaggle](https://www.kaggle.com/competitions/m5-forecasting-accuracy) (Walmart).
- Daily sales of 3,049 products in 10 stores, from Jan 29, 2011 to May 22, 2016.
- Also includes weekly prices, holidays/events and SNAP days (food stamp days).
- After reshaping, the sales table has 59,181,090 rows (one row per product, store and day).

**Scope:** to keep the project fast on a laptop, the models use only the **FOODS** category in store **CA_1** (1,437 products, 2,789,217 rows). FOODS is 68.6% of all units sold.

**Changes from the proposal:**
- Only one store and one category, instead of the full dataset.
- Gradient boosting from scikit-learn (`HistGradientBoostingRegressor`) instead of LightGBM. Same idea, easier to install.

## 4. Method

| Step | Script | What it does |
| --- | --- | --- |
| 1 | `01_load_data.py` | Loads the data into DuckDB and makes one row per product, store and day |
| 2 | `02_baselines.py` | Simple forecasts: naive, seasonal naive, 28-day moving average |
| 3 | `03_ml_models.py` | ML forecasts: Ridge, Lasso, gradient boosting |
| 4 | `04_purchase_simulation.py` | Places weekly orders and simulates 28 days of inventory |
| 5 | `05_error_by_demand_type.py` | Compares results for products that sell often vs. rarely |
| 6 | `06_make_charts.py` | Makes the charts in this README |
| 7 | `copilot.py`, `app.py` | AI copilot and Streamlit app |

Course concepts used: linear regression, Ridge and Lasso (regularization), tree-based methods (gradient boosting), cross validation (rolling-origin backtest), model evaluation (MAE, RMSE) and LLMs with tool use.

Important choices:
- **Fair test:** the forecasts were tested on 3 windows of 28 days at the end of the data (starting Feb 29, Mar 28 and Apr 25, 2016). Each method only saw the days before each window.
- **No look-ahead:** to forecast 28 days ahead, the ML models only use sales from 28 or more days before.
- **Not real zeros:** days with no price mean the product was not on sale yet, so they were left out.

## 5. Results

### 5.1 Forecast accuracy

Average of the 3 test windows (lower is better):

| Method | MAE | RMSE | WAPE |
| --- | --- | --- | --- |
| Moving average 28 | **1.468** | 2.810 | **68.4%** |
| Gradient boosting | 1.490 | **2.735** | 69.5% |
| Ridge | 1.513 | 2.813 | 70.5% |
| Lasso | 1.513 | 2.815 | 70.6% |
| Seasonal naive | 1.716 | 3.338 | 80.0% |
| Naive | 2.026 | 4.016 | 94.6% |

![Forecast error](reports/forecast_error.png)

- The 28-day moving average had the lowest MAE and WAPE in all 3 windows.
- Gradient boosting had the lowest RMSE in all 3 windows, so it makes fewer big errors.
- A likely reason: the moving average uses the most recent 28 days, while the ML models can only use sales from 28 or more days before.
- WAPE is high for all methods because most products sell only a few units a day (in the full data, 59.6% of the days on sale have zero sales).

### 5.2 What drives demand

Ridge coefficients (bigger number = stronger effect):

| Feature | Coefficient | Meaning |
| --- | --- | --- |
| mean_28 | +2.245 | recent sales are the strongest signal |
| lag_28 | +0.944 | sales on the same weekday 4 weeks before |
| Sunday / Saturday | +0.158 / +0.123 | weekends sell more |
| sell_price | −0.092 | higher price, lower sales |
| snap | +0.089 | SNAP days sell more food |
| is_event | −0.030 | events have a small effect |

### 5.3 Purchase simulation

The same ordering rule was used with two forecasts: the moving average (best MAE) and gradient boosting (best RMSE).

The data has no inventory or supplier information, so these values were **assumed**:
- lead time: 3 days
- orders: once a week
- safety stock: about 95% service level (same for both methods)
- holding cost: 25% of the price per year
- lost sale: 30% of the price

| Result (28 days) | Moving average 28 | Gradient boosting |
| --- | --- | --- |
| Lost sales (units) | 7,083 | **6,931** |
| Stockout days | 1,926 | **1,488** |
| Average stock (units) | 23,058 | **21,906** |
| Fill rate | 92.2% | **92.4%** |
| Total cost | **$6,964** | $7,135 |

![Purchase simulation](reports/purchase_simulation.png)

- Gradient boosting had **23% fewer stockout days** and **5% less stock**.
- The moving average was **2.4% cheaper**, because gradient boosting ran out of more expensive products (for example, FOODS_3_444 costs $6.98).
- Both reached about 92% fill rate, below the 95% target. The safety stock formula assumes normal demand, and it does not work as well for products with many zero-sales days.

**Lead time of 7 days instead of 3:**

| Result | Moving average 28 | Gradient boosting |
| --- | --- | --- |
| Stockout days | 2,208 | 1,702 |
| Fill rate | 90.1% | 90.2% |
| Total cost | $8,527 | $8,780 |

With a longer lead time, the total cost went up more than 20% for both methods. The comparison between them stayed the same.

### 5.4 Results by demand type

Products were grouped by how often they had zero sales in the year before the last window:
- **frequent:** zero sales on less than 30% of the days
- **medium:** 30% to 70%
- **intermittent:** more than 70%

Forecast error (MAE, last window):

| Demand type | Products | Moving average | Ridge | Gradient boosting |
| --- | --- | --- | --- | --- |
| Frequent | 345 | 2.722 | 2.689 | **2.618** |
| Medium | 808 | **1.256** | 1.318 | 1.287 |
| Intermittent | 284 | **0.819** | 0.898 | 0.899 |

Purchase simulation (fill rate and total cost):

| Demand type | Fill rate MA | Fill rate GB | Cost MA | Cost GB |
| --- | --- | --- | --- | --- |
| Frequent | **95.7%** | 94.5% | **$1,748** | $2,141 |
| Medium | 89.8% | **90.7%** | **$3,318** | $3,491 |
| Intermittent | 76.6% | **84.4%** | $1,898 | **$1,504** |

![Results by demand type](reports/error_by_demand_type.png)

The results do not agree:
- **Frequent products:** gradient boosting had the best forecast, but worse purchases.
- **Intermittent products:** gradient boosting had a worse forecast, but much better purchases (half the stockout days and 21% lower cost).

MAE treats forecasting too high and too low the same way. For inventory, forecasting too low is worse, because it causes stockouts. So **the best forecast by error is not always the best for buying.** Forecasts should also be tested with the decision they support.

### 5.5 AI copilot

The copilot uses Claude (`claude-haiku-5-5`) with 4 tools. The tools are Python functions that read the results in `exports/`:
- overview of the errors and the simulation
- products with the most lost sales
- details of one product
- what drives demand

Claude cannot read the files by itself. It asks for a tool, gets the numbers and answers with them.

![App overview](reports/app_overview.png)

![Product view](reports/app_product.png)

![Copilot answer](reports/app_chat.png)

Example question: *"Why did FOODS_3_444 run out of stock, and what should the buyer do?"*
- The copilot found that demand was 414 units, but both forecasts were close to zero, so the product was out of stock on 19 of 28 days.
- It suggested a manual order and a check of the recent sales.
- It also said that its tools do not show the sales history, so it could not confirm the cause.
- The chart shows the reason: the product sold nothing until May 3 and then 20 to 40 units a day.

## 6. Conclusions

- The simple 28-day moving average was very hard to beat on average error.
- Gradient boosting made fewer big errors and led to fewer stockout days, but at a slightly higher cost.
- ML helped the most with intermittent products, even with a worse error.
- The best method depends on what matters more to the business: fewer stockouts or lower cost.
- A longer lead time made both methods more expensive (more than 20%).
- The AI copilot makes the results easy to explore and answers with the real numbers.

## 7. Limitations

- Only one store and one category (FOODS, CA_1).
- Lead time and costs are assumptions, not real Walmart data.
- The simulation and the demand type analysis use only the last 28-day window.
- The models only look at the past, so they cannot predict sudden changes, like a product that starts selling (FOODS_3_444) or a big jump in sales (FOODS_3_566 sold about 27 units a day, but the forecasts were about 6).
- The copilot gives the right numbers, but its explanations still need a human check. In one test it said gradient boosting "holds more stock", but its own numbers showed less.

## 8. How to run

Run all commands from the `project_3` folder. [uv](https://docs.astral.sh/uv/) is needed.

**1. Download the data** (first accept the rules on the [M5 Kaggle page](https://www.kaggle.com/competitions/m5-forecasting-accuracy)):

```
uvx --with six kaggle auth login
uvx --with six kaggle competitions download -c m5-forecasting-accuracy -p data/raw
unzip data/raw/m5-forecasting-accuracy.zip -d data/raw
```

**2. Run the scripts in order:**

```
uv run --with-requirements requirements.txt src/01_load_data.py
uv run --with-requirements requirements.txt src/02_baselines.py
uv run --with-requirements requirements.txt src/03_ml_models.py
uv run --with-requirements requirements.txt src/04_purchase_simulation.py
uv run --with-requirements requirements.txt src/05_error_by_demand_type.py
uv run --with-requirements requirements.txt src/06_make_charts.py
```

**3. Open the app.** Create a `.env` file in the `project_3` folder with an Anthropic API key (`ANTHROPIC_API_KEY=...`), then run:

```
uv run --with-requirements requirements.txt streamlit run app.py
```

The app only reads the CSV files in `exports/`, so it works without running steps 1 and 2. The `data/` folder and the `.env` file are not in the repository.

## 9. Project structure

```
project_3/
├── README.md
├── requirements.txt
├── app.py                          Streamlit app
├── src/
│   ├── 01_load_data.py             data into DuckDB
│   ├── 02_baselines.py             simple forecasts
│   ├── 03_ml_models.py             ML forecasts
│   ├── 04_purchase_simulation.py   orders and inventory
│   ├── 05_error_by_demand_type.py  results by demand type
│   ├── 06_make_charts.py           charts
│   └── copilot.py                  AI copilot
├── exports/                        results (CSV)
├── reports/                        charts and app screenshots
└── data/                           Kaggle data (not in the repository)
```

## 10. Reflection

**What was learned**
- A simple baseline is very important. Without the moving average, the ML results would look better than they really are.
- Testing with time series needs care: test on future windows and never use future information.
- A lower forecast error does not always mean better decisions. This connects the class session on metrics (choose the measure by the cost of each mistake) with supply chain planning.
- Formulas like safety stock have assumptions, and they need to be checked with real data.
- Tool use makes an LLM much more useful, because the answers come from real results. But a person still needs to check the explanations.

**Challenges**
- Working with 59 million rows on a laptop. DuckDB helped a lot, and the scope was reduced to one store and one category.
- Many days with zero sales, which make every forecast look weak in percentage terms.
- No inventory or supplier data, so the simulation needed assumptions. A second lead time scenario was used to test them.
- Sudden changes in sales that no method based only on the past could predict.

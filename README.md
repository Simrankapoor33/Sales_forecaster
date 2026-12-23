# Sales Forecaster

Forecasts daily store sales one week ahead and tests whether a gradient boosting model (LightGBM) actually beats the simple rule "same as last week".

## Tech Stack
Python, pandas, NumPy, LightGBM, matplotlib

## Dataset
[Store Sales - Time Series Forecasting (Kaggle)](https://www.kaggle.com/competitions/store-sales-time-series-forecasting): 3,000,888 daily rows, 54 stores x 33 product families, 2013-01-01 to 2017-08-15. Only `train.csv` is used. It is not included in this repo (about 120 MB); accept the competition rules on Kaggle to download it.

## Weekly pattern
Average total daily sales by weekday (all stores, all families):

| Weekday | Mon | Tue | Wed | Thu | Fri | Sat | Sun |
|---|---|---|---|---|---|---|---|
| Average daily total | 617,543 | 569,926 | 593,245 | 505,269 | 579,574 | 772,206 | 825,218 |

Sunday and Saturday are the busiest days (about 44% and 35% above the Monday-Friday average of roughly 573,000), and Thursday is the quietest.

![Sales patterns](eda_sales_patterns.png)

## Approach
1. **Baseline:** predict today's sales = sales on the same weekday last week (`lag_7`).
2. **Complete date grid:** the file skips some dates (for example Dec 25). Shifting by rows would make "7 days ago" point to the wrong day, so every store x family x date combination is filled in before building lag features.
3. **Features** (every sales feature looks back at least 7 days, so this is a 7-day-ahead forecast): sales 7 and 28 days ago, 7-day and 28-day rolling averages (computed on data at least 7 days old), day of week, day of month, month, number of items on promotion, store, and product family.
4. **Model:** LightGBM trained on `log1p(sales)`, early stopping on a validation window.
5. **Time-based split, no random split:**

| Set | Period | Rows | Used for |
|---|---|---|---|
| Train | 2015-01-01 to 2017-06-20 | 1,603,800 | Fitting the model |
| Validation | 2017-06-21 to 2017-07-18 | 49,896 | Early stopping only |
| Test | 2017-07-19 to 2017-08-15 | 49,896 | Final comparison, never used for training or tuning |

## Results (test set, last 4 weeks, lower is better)

| Model | MAE | RMSE | RMSLE | WAPE % |
|---|---|---|---|---|
| Baseline (same as last week) | 86.927 | 313.827 | 0.547 | 18.506 |
| LightGBM | 62.119 | 220.699 | 0.396 | 13.225 |
| **Improvement** | **28.5%** | **29.7%** | **27.5%** | **28.5%** |

LightGBM beats the baseline in **all 33 product families** (RMSLE). Per-family numbers are in `results_by_family.csv`.

![Forecast vs actual](forecast_vs_actual.png)

### Feature importance

| Feature | Share of gain |
|---|---|
| lag_7 | 78.1% |
| roll_mean_7 | 15.4% |
| roll_mean_28 | 3.7% |
| lag_28 | 0.9% |
| onpromotion | 0.5% |
| family | 0.4% |
| day_of_month | 0.4% |
| month | 0.3% |
| dow | 0.2% |
| store_nbr | 0.2% |

![Feature importance](feature_importance.png)

## What I learned
- The model beats the baseline by roughly 28% on every metric, but it is mostly a **corrected version of last week's value**: `lag_7` carries 78% of the importance and the rolling averages most of the rest. The model's gain comes from smoothing out one-off spikes and dips in last week's number.
- Day-of-week has almost no importance (0.2%) **because `lag_7` already encodes the weekday** (it is the same weekday last week), not because the weekday does not matter.
- Promotions contributed only 0.5%. Their effect may already be reflected in the recent sales levels the model sees, so this does not prove promotions do not matter.
- Validation error (RMSE on the log scale of about 0.376) and test error (RMSLE 0.396) are close, which suggests the result is not an artifact of tuning on the validation window.

## Limitations
- **Single test window** (4 weeks, 19 Jul to 15 Aug 2017). Results may differ around holidays or in December; a rolling backtest over several windows would be more reliable.
- **7-day-ahead forecast only.** It does not forecast 28 days ahead without knowing recent sales.
- "Same as last week" is a deliberately simple baseline. A stronger one (for example the average of the last 4 same weekdays) would likely narrow the gap.
- Holidays, oil prices and transactions data from the competition were not used.
- RMSE and MAE are dominated by high-volume product families.

## Run
```bash
pip install -r requirements.txt
python sales_forecaster.py     # needs train.csv in the same folder
```
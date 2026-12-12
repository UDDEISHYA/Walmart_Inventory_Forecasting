# Walmart-Inventory-Forecasting

# Walmart Inventory Forecasting — Why a Better Forecast Doesn't Always Mean Better Shelves

<div align="center">

![Python](https://img.shields.io/badge/Python-3.10-blue?logo=python)
![Pandas](https://img.shields.io/badge/Pandas-Data%20Analysis-150458?logo=pandas)
![NumPy](https://img.shields.io/badge/NumPy-Numerical%20Computing-013243?logo=numpy)
![Matplotlib](https://img.shields.io/badge/Matplotlib-Visualization-11557c)
![scikit-learn](https://img.shields.io/badge/scikit--learn-Random%20Forest-F7931E?logo=scikit-learn)
![Focus](https://img.shields.io/badge/Focus-Forecast%20→%20Reorder%20Decision-critical)
![Data](https://img.shields.io/badge/Data-Walmart%20M5%20(Kaggle)-informational)
![Status](https://img.shields.io/badge/Status-Completed-brightgreen)

</div>

---

A project that takes a daily Walmart sales forecast and turns it into a reorder decision — then scores that decision on whether shelves stayed stocked, not on whether the forecast was accurate. Two forecasting methods (7-day moving average and Random Forest) are run through the same inventory policy, backtested on the same 90-day window, and stress-tested across 40 supplier-delay × safety-stock scenarios.

The punchline: the ML model wins on forecast accuracy. It doesn't win by much on the metric that actually matters — fill rate. And the parameters the analyst doesn't usually touch (supplier delay, safety stock) move the needle more than the model choice does.

---

## Thinking in Reverse: How Inversion Shaped Every Technical Decision

Most forecasting projects ask: "Which model predicts demand best?" I started by asking the opposite: **"What would make this analysis produce a great forecast that completely fails in an actual store?"**

That's Charlie Munger's Inversion Principle — instead of optimizing forward toward the best model, you catalog every way a correct-looking analysis could mislead you, and then design each step to prevent that specific failure.

The answer to my opening question was immediate: **evaluating a forecast on MAE alone, without ever checking whether it keeps products on shelves.** A forecast that's accurate on average can still trigger orders that arrive too late, too often. The forecast error doesn't tell you that — only a reorder simulation does.

Every technical decision that followed — from feature engineering to the backtesting architecture to the parameter sweep — was made by first asking: "What mistake would make this result useless for someone actually managing inventory?"

---

## Background

Demand forecasting is one of the most common machine learning applications in retail. Thousands of Kaggle notebooks predict sales with increasingly complex models and report MAE or RMSE as the final score.

But a demand forecast is not an inventory decision. Between the forecast and the shelf sits a reorder policy — a set of rules that decides how many units to order today, given the forecast, current stock, and what's already in transit. The forecast is an input to that policy, not the output.

This project does something most forecasting projects skip: **it closes the loop**. It takes two forecasts, feeds both into the same reorder policy, simulates 90 days of daily stock-and-demand dynamics, and scores on the KPIs a store manager actually cares about — fill rate (did customers find the product?) and average on-hand stock (how much capital is tied up on the shelf?).

The result is a head-to-head comparison where forecast accuracy is a means, not an end.

---

## Dataset

Daily unit sales from the Walmart M5 Forecasting Competition (Kaggle). The full dataset covers 30,490 product-store combinations across 10 Walmart stores in California, Texas, and Wisconsin over 1,941 days (Jan 2011 – May 2016).

This project focuses on **one product at one store**: FOODS_3_090 at CA_1 (a California location).

| Attribute | Value |
|-----------|-------|
| Product | FOODS_3_090 |
| Store | CA_1 (California) |
| Category | FOODS |
| Date range | 2011-01-29 → 2016-05-22 |
| Total days | 1,941 |
| Mean daily sales | ~67 units |
| Zero-sales days | Present (notable for a food item) |

The dataset ships as two files: `sales_train_evaluation.csv` (wide format — one column per day, one row per product-store) and `calendar.csv` (date metadata including weekdays and holidays). The wide format is pivoted to long format during loading.

> **Important assumption:** Sales are used as a proxy for demand. When inventory runs out, demand doesn't drop — it just goes unrecorded. This means the historical sales data *understates* true demand on stockout days. This is a known limitation of using POS data for demand estimation, and it means every forecast built on this data is conservative by construction.

---

## Project Structure

The analysis follows four milestones, each building toward the final inventory comparison:

**Milestone 1 — Warm-up Simulation:** A one-week toy example with 12 units of starting stock, constant demand of 4 units/day, and a single truck delivery. Two scenarios: delivery on day 4 (on time) vs. day 6 (late). The late delivery causes 8 missed units and drops fill rate from 100% to 71.4%. This isn't a data exercise — it's a mental model for everything that follows.

**Milestone 2 — Data Loading and Profiling:** Load the FOODS_3_090 series, pivot from wide to long, merge with calendar metadata, and profile the series (distribution, weekday patterns, zero-sales frequency).

**Milestone 3 — Feature Engineering, Forecasting, and Inventory Backtesting:** Build lag and rolling features (with leakage prevention), train two models on a chronological split, run both forecasts through the reorder simulation, and score on fill rate and stock levels. Then sweep 40 scenarios across supplier delay and safety stock to test robustness.

**Milestone 4 — Export:** Package all headline numbers into a JSON payload for downstream consumption.

---

## Technical Execution — Inversion at Every Step

### Feature Engineering — "How would I let the model cheat?"

The most common source of inflated forecast accuracy in time-series problems is data leakage — features that contain information from the future. A rolling mean computed over the last 7 days *including today* lets the model see today's sales when predicting today's sales. The error metrics look great. The model is useless in production.

**The inversion:** "What would make my test-set accuracy unrealistically high?" Answer: any feature where the computation window overlaps with the prediction target.

**The fix:** Every lag and rolling feature uses `shift(1)` *before* the rolling window. `lag_1` is yesterday's sales. `rolling_mean_7` is the mean of the 7 days ending *yesterday*, not today. `rolling_std_7` follows the same rule. The model never sees today's value when predicting today.

```
df["rolling_mean_7"] = df["sales"].shift(1).rolling(window=7).mean()
df["rolling_std_7"]  = df["sales"].shift(1).rolling(window=7).std()
```

This `shift(1)` before `rolling(7)` is the single most important line in the feature pipeline. Without it, the entire forecast evaluation is meaningless.

Additionally, day-of-week is encoded as a cyclic pair (sin/cos) rather than one-hot or ordinal. One-hot encoding creates 7 sparse features and loses the adjacency information (Monday is closer to Tuesday than to Friday). Ordinal encoding imposes a false linear ordering (day 6 is not "more" than day 1). Cyclic encoding preserves the circular structure of the week in two continuous features.

### Train/Test Split — "How would I test on data the model has already seen?"

Time-series data has an order. A random 80/20 split would scatter future observations into the training set, letting the model learn patterns it shouldn't know yet.

**The inversion:** "What split strategy would make my error metrics untrustworthy?" Answer: any split that doesn't respect chronological order.

**The fix:** A strict chronological split. The last 90 days become the test set. The model trains on everything before that. No shuffling, no cross-validation folds that mix time periods.

| Set | Rows | Date Range |
|-----|------|------------|
| Training | 1,844 | 2011-02-05 → 2016-02-22 |
| Test | 90 | 2016-02-23 → 2016-05-22 |

The 7-day gap at the start (Feb 5, not Jan 29) is intentional — that's how many rows the lag and rolling features consume before they produce their first valid value. Those rows are dropped (`dropna`), not imputed, because imputing lagged features with synthetic values defeats the purpose of having lags.

### Model Selection — "How would I over-engineer the forecast and miss the point?"

This project doesn't need the best possible forecast. It needs a *meaningfully better* forecast than the naive baseline — enough to test whether forecast quality actually translates into inventory performance.

**The inversion:** "What model complexity would make me lose sight of the inventory question?" Answer: anything that takes days to tune and shifts attention from the reorder policy to the model leaderboard.

**The fix:** Two deliberately simple methods:

| Method | What It Does | Complexity |
|--------|-------------|------------|
| 7-day moving average | Yesterday's trailing 7-day mean as tomorrow's forecast | Zero parameters |
| Random Forest | 250 trees, 6 features, `min_samples_leaf=3` | Minimal tuning |

The Random Forest is not hyperparameter-optimized. It doesn't need to be. The question isn't "can we squeeze another 0.5 MAE out of the model?" — it's "does a model that's demonstrably better on MAE also produce a demonstrably better reorder outcome?" The answer turns out to be: *barely*.

### Reorder Policy — "How would I simulate inventory in a way that doesn't match reality?"

An inventory simulation has to get the daily sequence right. Stock arrives, then customers buy, then orders are placed. Getting this order wrong — or computing everything simultaneously — creates impossible states (selling stock that hasn't arrived, ordering based on stock that's already been sold).

**The inversion:** "What simulation mistakes would produce fill rates that can't happen in a real store?" Answer: (1) letting demand be served before deliveries arrive that same morning, (2) allowing negative on-hand stock (implicit backorders when the policy assumes lost sales), (3) computing the order quantity based on stale inventory position.

**The fix:** A strict daily loop with three phases:

1. **Morning:** Receive any deliveries scheduled for today. Update on-hand stock.
2. **Daytime:** Serve demand. `sold = min(on_hand, demand)`. Missed demand is a lost sale — no backorders.
3. **Evening:** Compute inventory position (`on_hand + on_order`). If below the target level, place an order.

The target level formula:

```
target_level = forecast × (lead_time + review_period) + safety_stock
```

Both forecasts use identical parameters: 3-day promised lead time, 2-day supplier delay, 3-unit safety stock, and daily review. The only variable is the forecast itself — everything else is controlled.

Starting stock is computed from the training-set mean: `ceil(mean_daily_sales × (lead_time + review_period) + safety_stock) = 271 units`. This gives both policies the same warm start, so the first few days aren't dominated by the initial condition.

### Parameter Sweep — "How would I declare a winner based on one scenario?"

The base case uses specific values for supplier delay (2 days) and safety stock (3 units). Declaring the ML model "better" based on this single configuration ignores the possibility that the ranking flips under different conditions.

**The inversion:** "What would make my conclusion fragile?" Answer: testing one scenario and treating it as general.

**The fix:** A full grid sweep across 5 supplier delays × 4 safety stock levels × 2 forecast methods = **40 scenarios**. Each scenario runs the complete 90-day simulation independently. The results are visualized as side-by-side heatmaps showing fill rate as a function of supplier delay and safety stock, one panel per forecast method.

This sweep reveals the real finding: **supplier delay dominates.** Moving from 0-day to 5-day supplier delay drops fill rate from ~97% to <60% regardless of which forecast you use. Safety stock helps, but it's a second-order lever. The forecast method is a third-order lever.

---

## Key Findings

### The ML model wins on accuracy — but barely wins on the shelf

| Metric | 7-Day Average | Random Forest | Gap |
|--------|--------------|---------------|-----|
| MAE (units/day) | 17.56 | 13.82 | ML wins by 3.74 |
| RMSE (units/day) | 21.92 | 18.04 | ML wins by 3.88 |
| Fill rate | 75.8% | 78.8% | ML wins by 3.0 pts |
| Missed units (90 days) | 1,186 | 1,041 | ML saves 145 units |
| Avg. on-hand stock | 22.8 units | 76.4 units | ML carries 53.6 more |

The Random Forest cuts MAE by 21% relative to the naive baseline. That sounds significant. But it translates to only 3 percentage points of fill rate — from 75.8% to 78.8%. And the ML model achieves this by carrying 3.4× more average stock, which means 3.4× more capital tied up on the shelf.

A forecast improvement that requires tripling your inventory investment to gain 3 points of fill rate is not obviously a win. It depends on the cost of capital vs. the cost of lost sales — a question the forecast accuracy metric can't answer.

---

### Supplier delay matters more than model choice

The parameter sweep reveals that supplier delay is the dominant driver of fill rate:

| Supplier Delay | 7-Day Avg Fill Rate | ML Fill Rate | Difference |
|---------------|--------------------:|-------------:|-----------:|
| 0 days | 96.5–97.7% | 97.4–98.3% | ~1 pt |
| 1 day | 85.7–87.4% | 87.6–89.4% | ~2 pts |
| 2 days | 75.8–78.0% | 78.8–81.0% | ~3 pts |
| 3 days | 64.2–68.5% | 65.3–68.7% | ~1–2 pts |
| 5 days | 44.7–49.3% | 46.6–50.1% | ~1–2 pts |

Each additional day of supplier delay costs roughly 10 percentage points of fill rate. The forecast method, at best, recovers 2–3 of those points. **Negotiating one fewer day of supplier delay is worth more than any model upgrade.**

Safety stock is the second lever — adding 8 units of safety stock recovers 3–5 points across most delay scenarios. The forecast method is consistently the third lever.

---

### A 2-day delivery delay causes 8 missed units (toy example)

The warm-up simulation makes the core mechanism concrete before any ML enters the picture:

| Scenario | Missed Units | Fill Rate |
|----------|-------------|-----------|
| Truck arrives day 4 (on time) | 0 | 100% |
| Truck arrives day 6 (2 days late) | 8 | 71.4% |

This is the same dynamic that plays out in the full simulation — just at the scale of one week instead of 90 days.

---

### Neither policy achieves acceptable fill rate under realistic delays

At the base-case configuration (3-day lead time, 2-day supplier delay, 3-unit safety stock), both policies deliver fill rates in the 75–79% range. In retail, fill rates below 95% are generally considered problematic. Neither forecast method, at these parameter settings, produces a shelf customers can count on.

Reaching 95%+ fill rate requires either near-zero supplier delay (0 days) or a combination of 1-day delay with elevated safety stock (8+ units). This isn't a modeling problem — it's a supply chain problem. The forecast is a tool; the constraints are where the gap lives.

---

## Limitations

**Single product, single store** — FOODS_3_090 at CA_1 is one of 30,490 product-store combinations. Its demand pattern (mean ~67 units/day, notable weekday variation, some zero-sales days) may not generalize. A slow-moving item or a high-variance category would produce different dynamics.

**Sales ≠ demand** — when inventory runs out, real demand continues but sales don't. This means the training data *understates* demand during stockout periods, biasing all forecasts conservatively. This is a known limitation of POS-based demand estimation, and it means fill rates in the simulation are likely optimistic compared to what would happen with true uncensored demand.

**No price, promotion, or event features** — the Walmart M5 dataset includes price data, promotional indicators, SNAP benefit flags, and event calendars. This project uses only lagged sales and day-of-week. Adding these features would likely improve forecast accuracy, but the question of whether that improvement translates into inventory performance would remain.

**Fixed reorder policy** — the target-level policy is simple and deterministic. Real inventory management uses more sophisticated approaches (service-level optimization, demand classification, ABC/XYZ segmentation, stochastic lead-time models). A more flexible policy might extract more value from the ML forecast's accuracy advantage.

**No holding or stockout costs** — the analysis compares fill rate and average on-hand stock but doesn't assign dollar values. Without a cost model, the tradeoff between the ML model's higher fill rate and higher stock cannot be resolved quantitatively.

---

## Final Takeaway

If I had to present this to a supply chain operations team:

- **Don't evaluate a forecast in isolation.** A forecast is an input to a reorder policy. Score the *policy outcome* (fill rate, stock levels, missed sales), not the forecast's MAE. A model that wins on accuracy can lose on capital efficiency.
- **Supplier delay is the biggest lever.** Each day of delay costs ~10 points of fill rate. Negotiating faster deliveries outweighs any model upgrade. This isn't a data science finding — it's a procurement finding. But you need the simulation to see it.
- **Safety stock is the second lever.** It's cheaper to implement than faster deliveries and reliably recovers 3–5 points of fill rate across scenarios. The forecast method is a third-order effect.
- **Neither policy achieves retail-grade fill rates (~95%) under realistic delays.** The bottleneck isn't the model — it's the gap between when you need stock and when it arrives. Solving this requires changing the constraints, not the algorithm.

---

## Why Inversion, Not Just Forecasting

Most forecasting projects end with a leaderboard: which model had the lowest MAE? This project started by asking what that leaderboard *can't* tell you — and worked backward from there.

The inversion at the feature level (shift before rolling) prevented leakage. The inversion at the evaluation level (simulate the reorder policy, don't just score the forecast) prevented a misleading accuracy comparison. The inversion at the parameter level (sweep the operational parameters, not just the model hyperparameters) prevented a fragile conclusion.

The result isn't a better forecast. It's a more honest answer to the question a store manager actually asks: **"Will my shelves be stocked?"**

That's the question the forecast should be evaluated against. Inversion is what forces you to ask it.

---

## Tech Stack

- **Python** — core analysis and simulation
- **Pandas** — data loading, wide-to-long pivoting, time-series alignment
- **NumPy** — numerical operations, random seed control
- **Matplotlib** — visualizations (time series, heatmaps)
- **scikit-learn** — `RandomForestRegressor`, `mean_absolute_error`, `mean_squared_error`

---

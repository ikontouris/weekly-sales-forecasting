# Weekly Sales Forecasting

How accurately can an e-commerce business forecast next week's sales using only its sales history?

**SARIMA(1,0,1)(1,0,0)₅₂** achieved the lowest error across nine approaches on the final 52 weeks. Its **MAE of 76.89** was 25.69% lower than simply using the previous week's sales. Its **MAPE was 10.53%**.

## Test results

MAE measures the average absolute error in weekly sales units. MAPE expresses the absolute error as a percentage of each week's actual sales, averaged across weeks. Lower is better for both.

| Forecasting approach | MAE | MAPE |
| --- | ---: | ---: |
| **SARIMA(1,0,1)(1,0,0)₅₂** | **76.89** | **10.53%** |
| ARIMA(1,0,1) | 86.02 | 11.19% |
| GRU, sequence-to-vector | 86.44 | 11.14% |
| GRU, sequence-to-sequence | 87.73 | 11.37% |
| SimpleRNN | 87.96 | 11.23% |
| Seasonal naive, 52 weeks earlier | 92.32 | 13.42% |
| Naive, previous week | 103.47 | 13.84% |
| Linear regression, expanding window | 134.01 | 19.85% |
| Linear regression, fixed trend | 143.37 | 21.50% |

Adding a seasonal autoregressive term to ARIMA reduced test MAE by **10.62%**. The best GRU came close to ARIMA, while both time-only regressions struggled with recurring peaks.

[Full test scores](test_results.csv) · [Statistical model and baseline validation scores](results.csv)

## Data and evaluation

The source contains 3,107 dated sales records from an anonymized e-commerce business. Weekly totals sum available records from Monday through Sunday. Some dates have no row, and the data cannot distinguish closures from missing reports. Removing the two partial weeks at the boundaries of the analysis period leaves **529 consecutive weeks**.

| Period | First Monday | Last Monday | Weeks |
| --- | --- | --- | ---: |
| Training | 2016-06-06 | 2024-07-22 | 425 |
| Validation | 2024-07-29 | 2025-07-21 | 52 |
| Test | 2025-07-28 | 2026-07-20 | 52 |

- **Statistical models** use validation MAE to select one ARIMA and one SARIMA specification. Each forecast uses data through the previous week.
- **Linear regression** uses only the week number. One model keeps the original training fit throughout the test year. The other refits weekly using all prior sales.
- **Neural networks** use 16 observed weeks per forecast. Scaling uses training data only. Validation loss controls early stopping, and the weights stay fixed during testing.

The comparison covers one test year. Initial exploratory plots include this period. The 409 overlapping training windows give the networks limited history, and their 16-week inputs exclude the same week a year earlier.

## Explore the project

Open the notebooks on GitHub to inspect the saved charts and results without running code.

1. [ARIMA and SARIMA](Arima_Sarima.ipynb) covers aggregation, diagnostics, benchmarks and model selection.
2. [Linear regression](Machine_Learning.ipynb) compares fixed and expanding trends.
3. [Neural networks](Neural_Networks.ipynb) compares SimpleRNN and two GRU architectures.

[helper.py](helper.py) contains the shared forecast, evaluation, plotting and windowing functions.

## Run locally

Use Python 3.12. The [pinned packages](requirements.txt) reflect the original Python 3.12.14 environment. Run from the repository root.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m jupyterlab
```

Local execution requires `data/DAILY_SALES.csv` with columns `date` (YYYY-MM-DD) and `sales` (numeric), sorted by date.

**Running all cells fits models and writes results.** Each notebook updates its own rows in `test_results.csv`. The statistical notebook also writes `results.csv`.

- Git excludes local `.keras` and `.pkl` files. Only load trusted artifacts from the same dataset. SARIMA cache names encode model orders and evaluation period. The loader checks dates but cannot detect changes to sales values.
- To reuse saved neural networks, run sections 1 and 2, then section 4 onward with the three Keras files and `scaler.pkl` in the project root. Section 3 trains and replaces these files. Numerical results can vary slightly across hardware.

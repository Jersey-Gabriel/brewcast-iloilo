# Hybrid model design (Log-Trend + Tree residual model)

Required by the project rubric: *"The hybrid design must be diagrammed and its benefit shown against single models."*

## Why a hybrid?

Sales grow about 8 % per year. Random Forest and Gradient Boosting predict by averaging values they saw in
training, so on a **future, higher-selling year they under-predict** (test bias: −18 and −16 cups/day).
A linear model can extrapolate a trend, but may miss non-linear patterns. The hybrid combines both strengths.

## Diagram

```mermaid
flowchart LR
    X[Input features<br/>branch, date, weather,<br/>promo, events] --> S1
    X --> S2
    subgraph Stage 1 - trend
    S1["Linear regression<br/>log(cups) ~ branch + days_since_start"] --> T[trend estimate]
    end
    subgraph Stage 2 - everything else
    S2["Random Forest / Gradient Boosting<br/>learns log(cups) - trend estimate<br/>(never sees days_since_start)"] --> R[residual estimate]
    end
    T --> P["prediction = exp(trend + residual)"]
    R --> P
```

Implementation: `TrendResidualRegressor` in `brewcast/modeling.py`.

## Benefit shown against the single models (2025 held-out test set)

| Model | Test MAE (cups) | Test R² | Bias (cups) |
|---|---|---|---|
| Random Forest (single) | 26.58 | 0.744 | −18.4 |
| **Hybrid: Log-Trend + Random Forest** | **21.05** | 0.839 | −11.0 |
| Gradient Boosting (single) | 23.78 | 0.799 | −16.2 |
| **Hybrid: Log-Trend + Gradient Boosting** | **20.37** | 0.853 | −10.7 |
| Multiple Linear Regression, log target (final) | **18.15** | 0.882 | −0.7 |

The hybrid reduces error by 21 % (RF) and 14 % (GB) compared with the single tree models, confirming the
extrapolation diagnosis. It does not beat the log-linear model because the data's structure is itself
log-linear with ≈ 8 % random noise, so a model that is *already* linear has nothing left to learn from trees.

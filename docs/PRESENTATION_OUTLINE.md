# Presentation plan — 15 minutes + 5 minutes Q&A

Every member must present and answer questions. Suggested split for 6 members (adjust to your size).

| Min | Slide(s) | Content | Presenter |
|---|---|---|---|
| 0:00–1:30 | 1–2 | Problem: forecasting demand wastes stock/labor; target users; why ML. State clearly: *synthetic data, educational use*. | Member 6 |
| 1:30–4:00 | 3–5 | Data & EDA: 4 branches × 3 years, 3–4 key figures (growth trend, weekend/Dinagyang lift, weather), leakage (`revenue_php`). | Member 1 |
| 4:00–5:30 | 6–7 | Preprocessing & features: chronological split (train 2023–24, test 2025), expanding-window CV, ablation (lags didn't help). | Member 2 |
| 5:30–8:00 | 8–10 | Models: 6 candidates, hybrid diagram, tuning, selection **on validation**; the trend-extrapolation figure. | Member 3 |
| 8:00–10:00 | 11–12 | Test results (MAE 18.2, R² 0.88, MAPE 6.4 %), error analysis, effects (+36 % Dinagyang, +16 % promo), prediction interval (79.7 % coverage). | Member 4 |
| 10:00–13:30 | 13–14 | **Live demo** (script below). | Member 5 |
| 13:30–15:00 | 15 | Limitations, ethics (RA 10173, no personal data, branch effects ≠ staff quality), recommendations. | Member 6 |

## Live demo script (3.5 minutes)
1. Open the URL (wake it up beforehand). Show the disclaimer.
2. Forecast: **Mandurriao, a Saturday in January 2027** → Dinagyang box auto-ticks; read the plain-language sentence; show range and driver chart.
3. Toggle **promotion** off/on and watch the forecast change; explain the "what is driving this" bars.
4. Enter an invalid value (rainfall −5 is blocked by the field; try a bad CSV in Batch) → friendly message.
5. **Batch Forecast**: upload the template CSV → download results.
6. **About the Model**: show comparison table and effects. *Have a backup:* a screen recording and a local copy running.

## Likely Q&A (everyone should be able to answer)
- **Why did the simplest model win?** Data is multiplicative with ≈ 8 % noise and a growth trend; linear-on-log extrapolates it. Trees cannot predict above training levels; the hybrid fixes most but not all of it.
- **Isn't choosing the baseline suspicious?** No: selected on *validation* error; it also won on the unseen test year. We tested forests, boosting, two hybrids, extra features and lags.
- **How did you avoid leakage?** Dropped revenue; chronological split; scaler fitted inside each fold; test set only used once to report; folds split by date.
- **Why refit on all data for deployment?** To use the latest sales level (growth). Reported metrics come from the 2023–24-trained model.
- **What does the 80 % range mean?** From validation errors; 79.7 % of test days landed inside.
- **What if the real world differs from the data?** Data is synthetic; the app says so. Real POS data would require re-validation.
- **Fairness/misuse?** No personal data; branch effects are about demand; do not use as staff quotas.
- **Which factor matters most?** Branch, then weekend, then school calendar/temperature; Dinagyang gives the biggest single uplift (+36 %).

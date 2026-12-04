# ☕ BrewCast — Coffee Shop Demand Forecasting for Iloilo City

A machine-learning web app that predicts **how many cups a coffee-shop branch will sell on a given day**, from the
date, branch, expected weather and promotions/events. Final project for **CS 105 — Machine Learning Model
Development and Deployment** (ISAT-U CCI).

> ⚠️ **Educational use only.** The data is *synthetic* (provided by the instructor). Predictions are not for real
> business, financial, academic, agricultural, disaster or medical decisions.

## Project Information

- **Developer:** YOUR FULL NAME
- **Program:** Bachelor of Science in Information Technology
- **Year and Section:** YOUR YEAR AND SECTION
- **Institution:** Iloilo Science and Technology University
- **College:** College of Computing and Informatics
- **Course:** CS 105 — Machine Learning Model Development and Deployment
- **Academic Year:** 2026–2027
- **Live Application:** Pending deployment

## What it does

| Page | Purpose |
|---|---|
| **Forecast** | Pick branch + date; calendar flags and typical weather are auto-filled; get expected cups, an 80 % likely range, estimated revenue, a plain-language explanation and a chart of what drives the forecast. |
| **Batch Forecast** | Upload a CSV of many days/branches, get forecasts back as a CSV (with row-level validation messages). |
| **Sales Dashboard** | Explore the 2023–2025 history by branch, year, weekday and event. |
| **About the Model** | Algorithm, data source, test performance, model comparison, factor effects, limits and ethics. |

## Results (held-out test year 2025)

Final model: **Multiple Linear Regression on log(cups)** — chosen on cross-validation error, then confirmed on the test set.

| Metric | Value |
|---|---|
| MAE | **18.15 cups** |
| RMSE | 23.55 cups |
| R² | **0.882** |
| MAPE | 6.4 % |
| 80 % interval coverage | 79.7 % |

Six models were compared (baseline, log-baseline, Random Forest, Gradient Boosting, and two hybrids). Key finding:
sales grow ≈ 8 %/year, which tree models cannot extrapolate; a linear model on the log scale can. Details in
`docs/` and the notebook.

## Repository structure

```
brewcast/
├── streamlit_app.py            # app entry point (page frame + sidebar navigation)
├── app_pages/                  # Forecast · Batch Forecast · Sales Dashboard · About the Model
├── brewcast/                   # Python package: all logic shared by notebook, script and app
│   ├── config.py               #   paths, split dates, calendar rules, feature sets, limits
│   ├── data.py                 #   load/validate data, chronological split, date-based CV folds
│   ├── features.py             #   calendar rules + feature engineering (+ lag features for the ablation)
│   ├── modeling.py             #   preprocessing, 6 candidate models, hybrid TrendResidualRegressor
│   ├── training.py             #   CV, tuning, selection, test scoring, ablations, saving artifacts
│   ├── evaluation.py           #   metrics, CV loop, prediction-interval helpers
│   ├── explain.py              #   permutation importance, linear effects, per-prediction explanation
│   ├── inference.py            #   input validation + forecasting used by the app
│   ├── plots.py / reporting.py #   all figures
│   └── ui.py                   #   Streamlit helpers
├── scripts/train.py            # ONE command that reproduces everything and saves the model
├── notebooks/BrewCast_ML_Pipeline.ipynb   # narrated, executed notebook (Deliverable 2)
├── data/raw/                   # S4_iloilo_coffee_shop_daily_sales.csv
├── models/                     # brewcast_model.joblib + model_metadata.json (used by the app)
├── reports/                    # figures/ and tables/ produced by training
├── tests/                      # 24 pytest tests
├── docs/                       # deployment guide, team workflow, hybrid design, presentation plan, templates
├── .github/workflows/ci.yml    # runs the tests on every push
├── requirements.txt            # pinned runtime dependencies
└── requirements-dev.txt        # + notebook & test tools
```

## Quick start

Requires **Python 3.11+** (3.12 tested).

```bash
git clone https://github.com/Jersey-Gabriel/brewcast-iloilo
cd brewcast-iloilo
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements-dev.txt

streamlit run streamlit_app.py       # run the app (model files are already included)
python scripts/train.py              # (optional) retrain; ~3 minutes, add --quick for ~1 minute
pytest -q                            # run the tests
jupyter notebook notebooks/BrewCast_ML_Pipeline.ipynb
```

Deploy and GitHub steps: [`docs/DEPLOYMENT.md`](docs/DEPLOYMENT.md) · Team routine: [`docs/GITHUB_TEAM_WORKFLOW.md`](docs/GITHUB_TEAM_WORKFLOW.md)

## Method in brief

1. **Problem:** regression — predict `cups_sold` (time-ordered data → no random shuffling).
2. **Leakage control:** `revenue_php` is excluded (known only after sales happen).
3. **Split:** train/validation 2023-01-01 → 2024-12-31 (5 expanding-window CV folds × 60 days, split by date);
   test 2025 used once.
4. **Models:** Multiple Linear Regression (baseline, raw and log target), Random Forest, Gradient Boosting, and two
   hybrids (linear log-trend + tree on residuals — see [`docs/HYBRID_MODEL.md`](docs/HYBRID_MODEL.md)); tuned by random search.
5. **Selection:** lowest cross-validated MAE. Features/lag ablations showed no extra value, so the app needs no sales history.
6. **Deployment model:** chosen configuration refit on all 2023–2025 data; preprocessing is inside the saved
   pipeline, so the app applies exactly the training transformations.

## Data and citation

`S4_iloilo_coffee_shop_daily_sales.csv` — synthetic dataset provided by the course instructor (CS 105, ISAT-U CCI),
4,384 rows × 13 columns, 2023-01-01 to 2025-12-31, four Iloilo City branches. Findings are not real-world facts.

## Ethics, privacy and AI disclosure

No personal data is collected or stored (Data Privacy Act of 2012, RA 10173). Branch effects describe demand, not
branch or staff quality. Generative-AI assistance is disclosed in [`docs/AI_USE_STATEMENT.md`](docs/AI_USE_STATEMENT.md).

## Deliverables map

| # | Deliverable | Where |
|---|---|---|
| 1 | Proposal (+ member contributions) | `docs/` (`MEMBER_CONTRIBUTIONS.md`, your proposal .docx) |
| 2 | Notebook | `notebooks/BrewCast_ML_Pipeline.ipynb` |
| 3 | Source repository | this repo |
| 4 | Deployed app | link at the top of this README |
| 5 | Technical report (IMRaD, APA 7) | `docs/` |
| 6 | Presentation + demo | `docs/PRESENTATION_OUTLINE.md` |

## Acknowledgments

BrewCast was developed as an academic project for CS 105.

- Course instructor — provision of the synthetic dataset
  and project requirements.
- Claude (Anthropic) — AI-assisted initial application
  development, machine learning implementation, and documentation.
- ChatGPT (OpenAI) — AI-assisted code review, debugging,
  technical explanations, and user interface customization.
- Streamlit and the open-source Python community —
  application framework and machine learning libraries.

Further details regarding AI assistance are provided in
[AI Use Statement](docs/AI_USE_STATEMENT.md).

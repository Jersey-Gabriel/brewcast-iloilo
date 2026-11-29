# Team GitHub workflow (so every member's work shows in the history)

The rubric awards 5 % for "commit history showing every member's work". Follow this simple routine.

## Rules
1. **Never work directly on `main`.** Each task gets a branch: `git switch -c feature/<member>-<task>`
   (e.g. `feature/ana-eda-figures`).
2. **Commit your own work under your own GitHub account**, in small steps, with clear messages:
   `feat: add permutation importance`, `fix: handle empty CSV upload`, `docs: write results section`, `test: add batch validation tests`.
3. Open a **Pull Request**; another member reviews and merges. Reviewing also counts as contribution.
4. Pull before you start: `git switch main && git pull`.
5. Never commit passwords, API keys or `.env` files.

## Suggested task split (5–6 members) — each task maps to files

| Member | Task | Main files | Understand well enough to explain |
|---|---|---|---|
| 1 | Data understanding & EDA | `brewcast/plots.py` (EDA functions), notebook §2–3 | Distributions, seasonality, leakage |
| 2 | Preprocessing, split & feature engineering | `brewcast/data.py`, `brewcast/features.py`, notebook §3–4 | Why chronological split; ablation results |
| 3 | Modeling, hybrid & tuning | `brewcast/modeling.py`, `brewcast/training.py` | Why the hybrid exists; CV design; random search |
| 4 | Evaluation & interpretability | `brewcast/evaluation.py`, `brewcast/explain.py`, notebook §6–8 | Metrics, error analysis, effects, intervals |
| 5 | Web app | `streamlit_app.py`, `app_pages/`, `brewcast/inference.py`, `brewcast/ui.py` | Validation, caching, error handling |
| 6 | Report, tests, deployment, presentation | `docs/`, `tests/`, `.github/`, README | IMRaD report, CI, deployment |

(With 5 members, merge tasks 1+2 or 4+6.) **Everyone** also reads the other modules, because any member can be asked about any part during Q&A.

## Typical day-to-day commands

```bash
git switch main && git pull                  # start fresh
git switch -c feature/<you>-<task>           # new branch
# ...edit files...
pytest -q                                    # make sure tests still pass
git add <files> && git commit -m "feat: ..."
git push -u origin feature/<you>-<task>      # then open a Pull Request on GitHub
```

## If you retrain the model
`python scripts/train.py` rewrites `models/` and `reports/`. Commit those together with the code change,
and re-run the app locally before pushing, because a model file is tied to the library versions in `requirements.txt`.

# Step-by-step: push to GitHub and deploy

Deliverable 4 requires a **public live URL**. We use GitHub + Streamlit Community Cloud (free).

## A. Test locally first (5 minutes)

```bash
python -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -r requirements-dev.txt
python scripts/train.py              # optional: recreates models/ and reports/ (≈3 min)
pytest -q                            # all tests should pass
streamlit run streamlit_app.py       # opens http://localhost:8501
```

Click through every page and try a bad input (e.g. rainfall = −5) — you should see a friendly message, never a stack trace.

## B. Push to GitHub

1. Create an **empty public repository** on github.com (no README, no .gitignore — we already have them). Suggested name: `brewcast-iloilo`.
2. In the project folder:
   ```bash
   git init -b main
   git add .
   git commit -m "feat: initial BrewCast project"
   git remote add origin https://github.com/<your-username>/brewcast-iloilo.git
   git push -u origin main
   ```
3. Add the other members under **Settings → Collaborators**. Follow `docs/GITHUB_TEAM_WORKFLOW.md` so every member's commits appear (graded under *Code Quality and Repository*).
4. Confirm `models/brewcast_model.joblib` is in the repository (it must be — the app loads it). It is ≈ 2 KB, far below GitHub's limits.

## C. Deploy on Streamlit Community Cloud

1. Go to <https://share.streamlit.io> and sign in with GitHub.
2. **Create app → Deploy a public app from GitHub**.
3. Repository: `<your-username>/brewcast-iloilo` · Branch: `main` · **Main file path: `streamlit_app.py`**.
4. **Advanced settings → Python version: 3.12** (3.11 or newer works).
5. Click **Deploy**. The first build installs `requirements.txt` (a few minutes).
6. Copy the public URL (`https://<name>.streamlit.app`) into the README, the report and your presentation.

Every `git push` to `main` redeploys the app automatically.

## Troubleshooting

| Symptom | Cause | Fix |
|---|---|---|
| App says *"The trained model files were not found"* | `models/` not committed | `git add -f models/ && git commit && git push` |
| App says *"model could not be loaded"* | Different scikit-learn/pandas version than training | Keep `requirements.txt` pinned; re-run `python scripts/train.py`; commit the new `models/` |
| `ModuleNotFoundError: brewcast` | App started from another folder | Run from the repository root; on Cloud keep main file at the root |
| Plots missing on *About the Model* page | `reports/figures/` not committed | `git add reports/ && git commit && git push` |
| App sleeps after inactivity | Free-tier behaviour | Open the URL a few minutes before the demo to wake it |

## Alternative hosts (if Streamlit Cloud is unavailable)
Hugging Face Spaces (Streamlit SDK) or Render. Use the same `requirements.txt`; start command
`streamlit run streamlit_app.py --server.port $PORT --server.address 0.0.0.0`.

## Submission checklist (deadline: December 7, 2026)

- [ ] Live app URL works in an incognito window
- [ ] GitHub repository is public; commit history shows every member
- [ ] `docs/` contains: proposal (with member contributions), technical report, AI use statement
- [ ] Zip of the whole project uploaded to Google Drive (share link: "Anyone with the link can view")
- [ ] Link/files emailed to the instructor (address in the course requirement document)
- [ ] Every member has run the app, the notebook, and can explain the code

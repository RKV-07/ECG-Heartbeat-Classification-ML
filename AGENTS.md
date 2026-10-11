# AGENTS.md

## Project state

Greenfield research repo: ECG arrhythmia classification on the MIT-BIH dataset.
Only `README.md` and `.gitignore` are git-tracked. There is no Python package,
requirements file, tests, or CI yet — when adding code, also add the
toolchain files (e.g. `pyproject.toml`) since none exist to follow.

Intended pipeline (from README, not yet implemented):
novel peak detection (FrFT + TERMA fusion, DWT denoising) → SHAP-based feature
optimization → classifiers (LightGBM, XGBoost, RandomForest, SVM).
Reference paper: https://www.nature.com/articles/s41598-021-97118-5

## Data (`mitdb/` — local only, gitignored)

- `mitdb/` is a complete PhysioNet MIT-BIH Arrhythmia Database checkout (~90 MB),
  ignored at `.gitignore:220`. Never commit it; do not re-download if present.
- WFDB format: `<rec>.hea` header, `<rec>.dat` signal (format 212, 2 leads,
  usually MLII + V1), `<rec>.atr` annotations. 360 Hz, 650000 samples/record.
  Record list in `mitdb/RECORDS` (48 records). Read with the `wfdb` Python
  package (or `rdsamp`/`rdann`), not raw binary parsing.
- `mitdb/x_mitdb/` is the PhysioNet "excluded beats" subset — a different
  record set (`x_1xx`/`x_2xx`), not duplicates.
- `mitdb/package.json` ("salvor", vitepress) is part of the PhysioNet
  distribution's bundled docs — it is NOT project tooling. Ignore it.

## Conventions

- Python is the expected implementation language (per `.gitignore`).
- `.gitignore` is the stock Python template; generated artifacts, venvs,
  coverage output, and model dumps are already excluded. Add patterns there
  rather than force-adding files.
- Dependencies managed with `uv` (`uv add`, `uv run`), not raw pip.

## Code style

- Comments: only section tags at the top of a block, mapped to the
  validation checklist, e.g. `# null checks (8-12)` — no inline narration.
- Prefer efficient vectorized pandas/numpy/sklearn code over verbose
  loops; don't invent abstraction layers for one-off research scripts.
- `data_validation.py` is intentionally a single flat script; split into a
  package only if it becomes unmanageable.

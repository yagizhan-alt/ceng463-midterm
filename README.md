# CENG 463 Take-Home Midterm: reproducible code and report

Student: **Yağızhan Dağ**, ID **320201107**. Repository: https://github.com/yagizhan-alt/ceng463-midterm

## Contents

| Path | What it is |
|---|---|
| `report/report.tex`, `report/report.pdf` | LaTeX source and compiled 7-page main report (structure required by the exam) |
| `report/supplementary.tex`, `report/supplementary.pdf` | All tables and figures, grouped by question (referenced as "Suppl." in the report) |
| `src/common.py` | Seed, data loading, the fixed split, all preprocessing pipelines, metric helpers |
| `src/q1_data.py` | Q1: audit, stratified vs random splits, leakage demonstration |
| `src/q2_classification.py` (+ `q2_classification_models.py`) | Q2: Dummy, Logistic Regression, CategoricalNB / GaussianNB, k-NN; tuning, imbalance, error analysis |
| `src/q3_regression.py` | Q3: Dummy, OLS, Ridge, Lasso, decision tree, random forest regression on California Housing |
| `src/q4_trees.py` | Q4: decision tree, random forest, AdaBoost, gradient boosting, feature importance |
| `src/q5_selection.py` | Q5: CV of frozen candidates, robustness, paired bootstrap, multi-criteria selection, **single test evaluation** |
| `src/make_report_tables.py` | Converts the CSV results into the LaTeX tables used by the report (no hand-typed numbers) |
| `data/` | `adult.data` (UCI Adult, 48,842 rows), `housing.csv` (California Housing, 20,640 rows), `SHA256SUMS` |
| `results/tables/*.csv` | Every result table (machine-readable); `results/tables/tex/` = LaTeX versions |
| `results/figures/*.pdf/png` | Every figure |
| `results/*.json` | Selected hyper-parameters (`q2_best_params.json`, `q4_best_params.json`) and summaries, including the environment |
| `results/logs_*.txt` | Console output of the last full run |

## How to reproduce

```bash
python3.13 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
bash run_all.sh          # about 25 min on 4 CPU cores; rebuilds results/ and both PDFs
```

The scripts must run in this order, because Q4 reads the Q2 parameters and Q5 reads the Q2 and Q4 parameters:
`q1_data.py → q2_classification.py → q3_regression.py → q4_trees.py → q5_selection.py → make_report_tables.py`.
Run them from inside `src/`. LaTeX: `cd report && latexmk -pdf report.tex`, or upload `report/` together with `results/` to Overleaf, keeping the relative paths.

The data files are included, so no download is needed. Their sources:
- Adult: https://raw.githubusercontent.com/jbrownlee/Datasets/master/adult-all.csv (a mirror of UCI Adult, adult.data + adult.test combined)
- Housing: https://raw.githubusercontent.com/ageron/handson-ml2/master/datasets/housing/housing.csv

Verify them with `cd data && sha256sum -c SHA256SUMS`.

## Protocol summary
- Seed **463** everywhere. Adult: drop 52 exact duplicates, then a stratified 60/20/20 split (29,274 / 9,758 / 9,758).
- All imputation, scaling, encoding and binning live inside sklearn `Pipeline`s, so they are fitted on training rows (or training folds) only.
- Classification hyper-parameters are chosen on the validation set (macro-F1). Regression hyper-parameters are chosen by 5-fold CV inside the training set.
- The test set is used once, in `q5_selection.py` (classification) and at the end of `q3_regression.py` (regression), after all parameters are frozen.
- Metrics are deterministic for the pinned library versions. Wall-clock times (and the cost criterion in Q5d) depend on the machine.

Tested on: Python 3.13.18, Linux x86_64, 4 vCPU Intel Xeon 2.3 GHz, 15 GB RAM, no GPU.

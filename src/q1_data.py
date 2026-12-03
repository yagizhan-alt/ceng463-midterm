"""Question 1 - data audit, partitioning, leakage-safe preprocessing and a
controlled leakage demonstration (UCI Adult income dataset)."""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.compose import ColumnTransformer
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.metrics import roc_auc_score

from common import (SEED, CAT_COLS, NUM_COLS, TARGET, load_adult_raw, load_adult,
                    get_split, make_linear_preprocessor, make_tree_preprocessor,
                    save_table, save_json, FIG, env_summary)

out = {"environment": env_summary()}

# ---------------------------------------------------------------- (a) audit
raw = load_adult_raw()
out["raw_shape"] = raw.shape
out["exact_duplicates"] = int(raw.duplicated().sum())
out["class_counts_raw"] = raw[TARGET].value_counts().to_dict()

rows = []
for c in raw.columns:
    s = raw[c]
    kind = "numeric" if pd.api.types.is_numeric_dtype(s) else "categorical"
    note = ""
    if kind == "numeric":
        q1, q3 = s.quantile([.25, .75])
        iqr = q3 - q1
        n_out = int(((s < q1 - 3 * iqr) | (s > q3 + 3 * iqr)).sum()) if iqr > 0 else int((s != s.median()).sum())
        rng = f"[{s.min():g}, {s.max():g}]"
        extra = f"zeros={int((s == 0).mean() * 100)}%"
    else:
        n_out = np.nan
        vc = s.value_counts()
        rng = f"{vc.index[0]} ({vc.iloc[0] / len(s):.0%})"
        extra = f"levels<0.1%: {(vc / len(s) < 0.001).sum()}"
    rows.append({"column": c, "type": kind, "missing": int(s.isna().sum()),
                 "missing_pct": 100 * s.isna().mean(), "unique": s.nunique(),
                 "range_or_mode": rng, "extreme_3IQR": n_out, "note": extra})
audit = pd.DataFrame(rows)
save_table(audit, "q1_audit", float_fmt="%.2f")

# specific anomaly checks reported in the text
edu_map = raw.groupby("education")["education-num"].nunique()
out["education_to_num_one_to_one"] = bool((edu_map == 1).all())
out["capital_gain_99999"] = int((raw["capital-gain"] == 99999).sum())
out["hours_99"] = int((raw["hours-per-week"] == 99).sum())
out["age_90"] = int((raw["age"] == 90).sum())
out["rows_with_any_missing"] = int(raw.isna().any(axis=1).sum())
out["missing_workclass_and_occupation_together"] = int(
    (raw["workclass"].isna() & raw["occupation"].isna()).sum())
out["workclass_never_worked"] = int((raw["workclass"] == "Never-worked").sum())
# relationship is (almost) determined by sex x marital status -> redundant predictors
ct = pd.crosstab(raw["relationship"], raw["sex"])
out["relationship_by_sex"] = ct.to_dict()
# positive rate by missingness (is missingness informative?)
out["pos_rate_occupation_missing"] = float((raw.loc[raw["occupation"].isna(), TARGET] == ">50K").mean())
out["pos_rate_occupation_present"] = float((raw.loc[raw["occupation"].notna(), TARGET] == ">50K").mean())

X, y = load_adult()
out["clean_shape"] = X.shape
out["class_counts_clean"] = y.value_counts().to_dict()
out["positive_rate"] = float(y.mean())
X_tr, X_va, X_te, y_tr, y_va, y_te = get_split(X, y)
out["split_sizes"] = {"train": len(X_tr), "val": len(X_va), "test": len(X_te)}
out["split_pos_rates"] = {"train": float(y_tr.mean()), "val": float(y_va.mean()),
                          "test": float(y_te.mean())}
lin = make_linear_preprocessor().fit(X_tr)
out["n_features_linear"] = int(len(lin.get_feature_names_out()))
out["n_features_tree"] = int(make_tree_preprocessor().fit(X_tr).transform(X_tr).shape[1])
unseen = {c: int((~X_te[c].dropna().isin(X_tr[c].dropna().unique())).sum()) for c in CAT_COLS}
out["test_levels_unseen_in_train"] = unseen

# ---------------------------------------------- (b) stratified vs random split
def deviations(stratify: bool, n_rep: int, Xs, ys):
    p = ys.mean()
    devs = []
    for r in range(n_rep):
        s = ys if stratify else None
        _, _, ytmp, yte = train_test_split(Xs, ys, test_size=.2, stratify=s, random_state=r)
        s2 = ytmp if stratify else None
        _, _, ytr, yva = train_test_split(ytmp.to_frame(), ytmp, test_size=.25, stratify=s2, random_state=r)
        devs.append([abs(ytr.mean() - p), abs(yva.mean() - p), abs(yte.mean() - p)])
    return np.array(devs) * 100  # percentage points

rows = []
rng = np.random.RandomState(SEED)
for n in [len(y), 2000, 300]:
    idx = rng.choice(len(y), n, replace=False) if n < len(y) else np.arange(len(y))
    Xs, ys = X.iloc[idx], y.iloc[idx]
    for strat in (False, True):
        d = deviations(strat, 500, Xs, ys)
        rows.append({"n": n, "sampling": "stratified" if strat else "random",
                     "mean_abs_dev_train_pp": d[:, 0].mean(),
                     "mean_abs_dev_val_pp": d[:, 1].mean(),
                     "mean_abs_dev_test_pp": d[:, 2].mean(),
                     "max_abs_dev_test_pp": d[:, 2].max(),
                     "p95_abs_dev_test_pp": np.percentile(d[:, 2], 95)})
strat_tab = pd.DataFrame(rows)
save_table(strat_tab, "q1_stratification", float_fmt="%.3f")

# stratifying on y does not protect rare *subgroups*: share of a rare level
rare = "Armed-Forces"
share = []
for r in range(500):
    _, Xte_r, _, _ = train_test_split(X, y, test_size=.2, stratify=y, random_state=r)
    share.append((Xte_r["occupation"] == rare).sum())
out["armed_forces_total"] = int((X["occupation"] == rare).sum())
out["armed_forces_in_test_min_max"] = [int(min(share)), int(max(share))]

# ------------------------------------------- (d) controlled leakage demonstration
cv = StratifiedKFold(5, shuffle=True, random_state=SEED)

# D1: scaling + encoding fitted on all development rows vs inside each fold
X_dev = pd.concat([X_tr, X_va]); y_dev = pd.concat([y_tr, y_va])
lr = LogisticRegression(max_iter=2000)
valid = Pipeline([("prep", make_linear_preprocessor()), ("lr", lr)])
s_valid = cross_val_score(valid, X_dev, y_dev, cv=cv, scoring="roc_auc")
Z_all = make_linear_preprocessor().fit_transform(X_dev)   # INVALID: fitted on all rows
s_invalid = cross_val_score(LogisticRegression(max_iter=2000), Z_all, y_dev, cv=cv, scoring="roc_auc")
out["leak_scaling"] = {"valid_mean": s_valid.mean(), "valid_std": s_valid.std(),
                       "invalid_mean": s_invalid.mean(), "invalid_std": s_invalid.std()}

# D2: supervised feature selection on all rows. Small labelled sample (n=400)
# + 2,000 pure-noise columns, the classic "p >> n" situation in which the
# leak is most dangerous. Repeated over 20 seeds.
N_NOISE, N_SMALL, K = 2000, 400, 20
rows = []
for rep in range(20):
    rs = np.random.RandomState(1000 + rep)
    Xs, _, ys, _ = train_test_split(X_tr, y_tr, train_size=N_SMALL, stratify=y_tr, random_state=1000 + rep)
    noise_s = rs.normal(size=(N_SMALL, N_NOISE))
    noise_v = rs.normal(size=(len(X_va), N_NOISE))
    for variant in ("noise_only", "real_plus_noise"):
        if variant == "noise_only":
            A_s, A_v = noise_s, noise_v
            pre = None
        else:
            pre = make_linear_preprocessor().fit(Xs)          # fitted on the 400 rows only
            A_s = np.hstack([pre.transform(Xs), noise_s])
            A_v = np.hstack([pre.transform(X_va), noise_v])
        model = lambda: LogisticRegression(max_iter=2000, C=1.0)
        # VALID: selection refitted inside every training fold
        pipe = Pipeline([("sel", SelectKBest(f_classif, k=K)), ("lr", model())])
        cv_valid = cross_val_score(pipe, A_s, ys, cv=cv, scoring="roc_auc").mean()
        # INVALID (demonstration only): selection uses labels of ALL 400 rows,
        # including the rows that later act as CV test folds.
        sel = SelectKBest(f_classif, k=K).fit(A_s, ys)
        cv_invalid = cross_val_score(model(), sel.transform(A_s), ys, cv=cv, scoring="roc_auc").mean()
        # what the model actually achieves on genuinely unseen data (validation set)
        pipe.fit(A_s, ys)
        held = roc_auc_score(y_va, pipe.predict_proba(A_v)[:, 1])
        rows.append({"rep": rep, "variant": variant, "cv_valid": cv_valid,
                     "cv_invalid": cv_invalid, "heldout_val": held})
leak = pd.DataFrame(rows)
leak.to_csv(FIG.parent / "tables" / "q1_leakage_reps.csv", index=False)
summ = leak.groupby("variant")[["cv_valid", "cv_invalid", "heldout_val"]].agg(["mean", "std"])
summ.columns = [f"{a}_{b}" for a, b in summ.columns]
summ = summ.reset_index()
save_table(summ, "q1_leakage_summary", float_fmt="%.3f")

fig, ax = plt.subplots(figsize=(6.2, 3.2))
pos = 0
labels = []
for v in ("noise_only", "real_plus_noise"):
    sub = leak[leak.variant == v]
    for j, (col, lab, colr) in enumerate([("cv_invalid", "CV, selection on all rows (INVALID)", "#c0392b"),
                                          ("cv_valid", "CV, selection inside folds (valid)", "#2471a3"),
                                          ("heldout_val", "true held-out validation", "#7f8c8d")]):
        ax.boxplot(sub[col], positions=[pos], widths=.6, patch_artist=True,
                   boxprops=dict(facecolor=colr, alpha=.6), medianprops=dict(color="k"))
        if v == "noise_only":
            labels.append(lab)
        pos += 1
    pos += 1
ax.set_xticks([1, 5]); ax.set_xticklabels(["2,000 noise features", "real + 2,000 noise features"])
ax.axhline(.5, ls=":", c="grey")
ax.set_ylabel("ROC-AUC")
from matplotlib.patches import Patch
ax.legend(handles=[Patch(color=c, alpha=.6, label=l) for c, l in zip(["#c0392b", "#2471a3", "#7f8c8d"], labels)],
          fontsize=7, loc="lower right")
ax.set_title("Leakage demo: feature selection before vs inside CV (20 repeats, n=400)", fontsize=9)
fig.tight_layout(); fig.savefig(FIG / "q1_leakage.pdf"); fig.savefig(FIG / "q1_leakage.png", dpi=150)

# class distribution figure
fig, ax = plt.subplots(1, 2, figsize=(6.4, 2.4))
y.value_counts().sort_index().plot.bar(ax=ax[0], color=["#2471a3", "#c0392b"])
ax[0].set_xticklabels(["<=50K", ">50K"], rotation=0); ax[0].set_title("Class counts (after de-dup.)", fontsize=9)
miss = raw.isna().mean().loc[lambda s: s > 0] * 100
miss.plot.barh(ax=ax[1], color="#7f8c8d"); ax[1].set_xlabel("% missing"); ax[1].set_title("Missing values", fontsize=9)
fig.tight_layout(); fig.savefig(FIG / "q1_class_missing.pdf")

save_json(out, "q1_summary")
print(audit.to_string()); print(strat_tab.to_string()); print(summ.to_string())
import json; print(json.dumps({k: v for k, v in out.items() if k != "environment"}, indent=1, default=str))

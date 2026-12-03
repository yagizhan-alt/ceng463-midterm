"""Question 2 - Logistic Regression, Naive Bayes, k-NN and a majority-class
baseline on the fixed Adult split. Hyper-parameters are chosen on the
validation set (macro-F1); the test set is not touched here."""
import itertools
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.base import clone
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.metrics import (ConfusionMatrixDisplay, confusion_matrix, f1_score,
                             precision_recall_curve, roc_curve)

from common import (SEED, NUM_COLS, CAT_COLS, adult_split, make_linear_preprocessor,
                    make_nb_preprocessor, UnseenAwareCategoricalNB, clf_metrics,
                    scores_of, save_table, save_json, FIG, TAB, timed_fit)

X_tr, X_va, X_te, y_tr, y_va, y_te = adult_split()
del X_te, y_te  # the test set is not used anywhere in Question 2


from q2_classification_models import build


GRIDS = {
    "Dummy": [{}],
    "LogReg": [dict(C=C, class_weight=w) for C, w in itertools.product(
        [0.001, 0.01, 0.1, 1, 10, 100], [None, "balanced"])],
    "CategoricalNB": [dict(alpha=a, n_bins=b) for a, b in itertools.product(
        [0.001, 0.01, 0.1, 0.5, 1, 5], [3, 5, 10, 20, 30, 50])],
    "GaussianNB": [dict(var_smoothing=v) for v in [1e-9, 1e-6, 1e-3, 1e-2, 1e-1, 1.0]],
    "kNN": [dict(n_neighbors=k, weights=w, p=p) for k, w, p in itertools.product(
        [1, 5, 15, 31, 51, 101, 151, 201, 301], ["uniform", "distance"], [1, 2])],
}

# ------------------------------------------------------------- (b) tuning
records = []
for fam, grid in GRIDS.items():
    for hp in grid:
        m = build(fam, **hp)
        t = timed_fit(m, X_tr, y_tr)
        pred = m.predict(X_va)
        rec = {"family": fam, "params": str(hp), "fit_s": t,
               "train_macro_f1": f1_score(y_tr, m.predict(X_tr), average="macro") if fam != "kNN" else np.nan}
        rec.update(clf_metrics(y_va, pred, scores_of(m, X_va)))
        records.append(rec)
        print(fam, hp, f"val macroF1={rec['macro_f1']:.4f}")
tune = pd.DataFrame(records)
tune.to_csv(TAB / "q2_tuning_all.csv", index=False)

best = {}
for fam in GRIDS:
    sub = tune[tune.family == fam].sort_values(["macro_f1", "roc_auc"], ascending=False)
    best[fam] = eval(sub.iloc[0]["params"])
save_json(best, "q2_best_params")

# compact tuning tables for the report
lr_tab = tune[tune.family == "LogReg"][["params", "accuracy", "macro_f1", "roc_auc", "recall_1"]]
save_table(lr_tab, "q2_tuning_logreg")
nb_tab = tune[tune.family == "CategoricalNB"].copy()
nb_tab["alpha"] = nb_tab.params.map(lambda s: eval(s)["alpha"])
nb_tab["n_bins"] = nb_tab.params.map(lambda s: eval(s)["n_bins"])
save_table(nb_tab.pivot(index="alpha", columns="n_bins", values="macro_f1").reset_index(),
           "q2_tuning_nb")
kn_tab = tune[tune.family == "kNN"].copy()
kn_tab["k"] = kn_tab.params.map(lambda s: eval(s)["n_neighbors"])
kn_tab["cfg"] = kn_tab.params.map(lambda s: f"{eval(s)['weights']}, p={eval(s)['p']}")
save_table(kn_tab.pivot(index="k", columns="cfg", values="macro_f1").reset_index(), "q2_tuning_knn")

# ------------------------------------------------- (c) finalized candidates
final_rows, models, cms = [], {}, {}
for fam in ["Dummy", "LogReg", "CategoricalNB", "GaussianNB", "kNN"]:
    m = build(fam, **best[fam]); m.fit(X_tr, y_tr); models[fam] = m
    pred = m.predict(X_va)
    r = {"model": fam, "params": str(best[fam])}
    r.update(clf_metrics(y_va, pred, scores_of(m, X_va)))
    final_rows.append(r); cms[fam] = confusion_matrix(y_va, pred)
final = pd.DataFrame(final_rows)
save_table(final[["model", "accuracy", "macro_f1", "precision_0", "recall_0", "f1_0",
                  "precision_1", "recall_1", "f1_1", "roc_auc", "pr_auc"]], "q2_final_val")
save_table(final[["model", "params"]], "q2_final_params")
save_table(final[["model", "tn", "fp", "fn", "tp"]], "q2_confusion", float_fmt="%d")

fig, axes = plt.subplots(1, 5, figsize=(12, 2.6))
for ax, (fam, cm) in zip(axes, cms.items()):
    ConfusionMatrixDisplay(cm, display_labels=["<=50K", ">50K"]).plot(ax=ax, colorbar=False, values_format="d")
    ax.set_title(fam, fontsize=9)
fig.tight_layout(); fig.savefig(FIG / "q2_confusion.pdf")

fig, ax = plt.subplots(1, 2, figsize=(8, 3.2))
for fam in ["LogReg", "CategoricalNB", "GaussianNB", "kNN"]:
    s = scores_of(models[fam], X_va)
    fpr, tpr, _ = roc_curve(y_va, s); ax[0].plot(fpr, tpr, label=fam)
    pr, rc, _ = precision_recall_curve(y_va, s); ax[1].plot(rc, pr, label=fam)
ax[0].plot([0, 1], [0, 1], ":", c="grey"); ax[0].set_xlabel("FPR"); ax[0].set_ylabel("TPR"); ax[0].set_title("ROC (validation)", fontsize=9)
ax[1].axhline(y_va.mean(), ls=":", c="grey", label="prevalence"); ax[1].set_xlabel("Recall"); ax[1].set_ylabel("Precision"); ax[1].set_title("Precision-Recall (validation)", fontsize=9)
ax[1].legend(fontsize=7); fig.tight_layout(); fig.savefig(FIG / "q2_roc_pr.pdf")

# ------------------------------------------------------ (d) class imbalance
C_best = best["LogReg"]["C"]
rows = []
def add(name, model, Xfit, yfit, thr=0.5):
    model.fit(Xfit, yfit)
    s = scores_of(model, X_va); pred = (s >= thr).astype(int)
    r = {"intervention": name}; r.update(clf_metrics(y_va, pred, s)); rows.append(r)
    return model

rs = np.random.RandomState(SEED)
pos_idx = np.where(y_tr.values == 1)[0]; neg_idx = np.where(y_tr.values == 0)[0]
over = np.concatenate([neg_idx, pos_idx, rs.choice(pos_idx, len(neg_idx) - len(pos_idx), replace=True)])
X_over, y_over = X_tr.iloc[over], y_tr.iloc[over]   # resampling uses TRAINING rows only

add("LR, no weighting", build("LogReg", C=C_best, class_weight=None), X_tr, y_tr)
add("LR, class_weight=balanced", build("LogReg", C=C_best, class_weight="balanced"), X_tr, y_tr)
add("LR, random oversampling (train only)", build("LogReg", C=C_best, class_weight=None), X_over, y_over)
kbest = best["kNN"]
add("kNN, no resampling", build("kNN", **kbest), X_tr, y_tr)
add("kNN, random oversampling (train only)", build("kNN", **kbest), X_over, y_over)
imb = pd.DataFrame(rows)
save_table(imb[["intervention", "accuracy", "macro_f1", "recall_0", "recall_1", "precision_1", "f1_1", "fn", "fp"]],
           "q2_imbalance")

# threshold sweep for the unweighted LR (decision threshold is a separate lever)
lr_plain = build("LogReg", C=C_best, class_weight=None).fit(X_tr, y_tr)
s = lr_plain.predict_proba(X_va)[:, 1]
th = np.linspace(.05, .95, 91)
sweep = pd.DataFrame({"threshold": th,
                      "macro_f1": [f1_score(y_va, s >= t, average="macro") for t in th],
                      "accuracy": [np.mean((s >= t) == y_va) for t in th],
                      "recall_pos": [np.mean(s[y_va == 1] >= t) for t in th],
                      "recall_neg": [np.mean(s[y_va == 0] < t) for t in th]})
sweep.to_csv(TAB / "q2_threshold_sweep.csv", index=False)
fig, ax = plt.subplots(figsize=(5, 3))
for c in ["macro_f1", "accuracy", "recall_pos", "recall_neg"]:
    ax.plot(sweep.threshold, sweep[c], label=c)
ax.axvline(.5, ls=":", c="grey"); ax.set_xlabel("decision threshold on P(>50K)"); ax.legend(fontsize=7)
ax.set_title("Unweighted LR: threshold vs metrics (validation)", fontsize=9)
fig.tight_layout(); fig.savefig(FIG / "q2_threshold.pdf")
bt = sweep.loc[sweep.macro_f1.idxmax()]
extra = {"best_threshold_val": float(bt.threshold), "best_threshold_macro_f1": float(bt.macro_f1),
         "acc_dummy": float(final.loc[final.model == "Dummy", "accuracy"].iloc[0])}

# ------------------------------------------------------- (e) error analysis
cand_name = final[final.model != "Dummy"].sort_values("macro_f1", ascending=False).iloc[0]["model"]
cand = models[cand_name]
s = scores_of(cand, X_va); pred = cand.predict(X_va)
err = X_va.copy(); err["y_true"] = y_va.values; err["y_pred"] = pred; err["p_pos"] = s
wrong = err[err.y_true != err.y_pred]
fn = wrong[wrong.y_true == 1].sort_values("p_pos").head(6)
fp = wrong[wrong.y_true == 0].sort_values("p_pos", ascending=False).head(6)
mid = wrong.iloc[(wrong.p_pos - .5).abs().argsort()[:4]]
examples = pd.concat([fn.assign(kind="FN (confident)"), fp.assign(kind="FP (confident)"),
                      mid.assign(kind="borderline")])
examples = examples[["kind", "age", "workclass", "education-num", "marital-status", "occupation",
                     "relationship", "sex", "capital-gain", "capital-loss", "hours-per-week", "p_pos"]]
save_table(examples.reset_index(names="row"), "q2_error_examples", float_fmt="%.2f")

# group-level profile of errors versus correct predictions
def prof(d):
    return pd.Series({
        "n": len(d), "married_civ": (d["marital-status"] == "Married-civ-spouse").mean(),
        "edu_num_mean": d["education-num"].mean(), "age_mean": d["age"].mean(),
        "hours_mean": d["hours-per-week"].mean(), "capgain>0": (d["capital-gain"] > 0).mean(),
        "occ_missing": d["occupation"].isna().mean(),
        "female": (d["sex"] == "Female").mean()})
groups = {"TP": err[(err.y_true == 1) & (err.y_pred == 1)], "FN": err[(err.y_true == 1) & (err.y_pred == 0)],
          "TN": err[(err.y_true == 0) & (err.y_pred == 0)], "FP": err[(err.y_true == 0) & (err.y_pred == 1)]}
profile = pd.DataFrame({k: prof(v) for k, v in groups.items()}).T.reset_index(names="group")
save_table(profile, "q2_error_profile", float_fmt="%.3f")

# error rate by marital-status x sex (subgroup failures hidden by accuracy)
err["correct"] = err.y_true == err.y_pred
sg = err.groupby("marital-status").agg(n=("correct", "size"), pos_rate=("y_true", "mean"),
                                       acc=("correct", "mean")).reset_index()
sg["recall_pos"] = err[err.y_true == 1].groupby("marital-status")["correct"].mean().reindex(sg["marital-status"]).values
save_table(sg, "q2_subgroup", float_fmt="%.3f")
extra["error_candidate"] = cand_name
save_json(extra, "q2_extra")
print(final.to_string()); print(imb.to_string()); print(profile.to_string()); print(sg.to_string()); print(extra)
print(examples.to_string())

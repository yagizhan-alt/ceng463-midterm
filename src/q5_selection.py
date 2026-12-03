"""Question 5 - cross-validation of frozen candidates, controlled robustness
study, paired bootstrap, multi-criteria selection and the ONE final test-set
evaluation. Hyper-parameters are read from the JSON files written by Q2/Q4
and are not changed here."""
import time
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.base import clone
from sklearn.ensemble import AdaBoostClassifier, GradientBoostingClassifier, RandomForestClassifier
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier

from common import (SEED, NUM_COLS, CAT_COLS, adult_split, make_tree_preprocessor, clf_metrics,
                    scores_of, save_table, save_json, load_json, FIG, TAB)
from q2_classification_models import build as build_q2

X_tr, X_va, X_te, y_tr, y_va, y_te = adult_split()
q2 = load_json("q2_best_params"); q4 = load_json("q4_best_params")
def tp(est): return Pipeline([("prep", make_tree_preprocessor()), ("clf", est)])
mf = q4["RandomForest"]["max_features"]
CANDS = {
    "LogReg": build_q2("LogReg", **q2["LogReg"]),
    "CategoricalNB": build_q2("CategoricalNB", **q2["CategoricalNB"]),
    "kNN": build_q2("kNN", **q2["kNN"]),
    "DecisionTree": tp(DecisionTreeClassifier(random_state=SEED, **q4["DecisionTree"])),
    "RandomForest": tp(RandomForestClassifier(random_state=SEED, n_jobs=-1, n_estimators=q4["RandomForest"]["n_estimators"],
                                              max_depth=q4["RandomForest"]["max_depth"], max_features=mf)),
    "AdaBoost": tp(AdaBoostClassifier(estimator=DecisionTreeClassifier(max_depth=1), random_state=SEED,
                                      n_estimators=q4["AdaBoost"]["n_estimators"],
                                      learning_rate=q4["AdaBoost"]["learning_rate"])),
    "GradBoost": tp(GradientBoostingClassifier(max_depth=3, random_state=SEED,
                                               n_estimators=q4["GradBoost"]["n_estimators"],
                                               learning_rate=q4["GradBoost"]["learning_rate"])),
}
FAMILY = {"LogReg": "linear", "CategoricalNB": "probabilistic", "kNN": "instance-based", "DecisionTree": "tree",
          "RandomForest": "ensemble (bagging)", "AdaBoost": "ensemble (boosting)", "GradBoost": "ensemble (boosting)"}
save_table(pd.DataFrame([{"model": k, "family": FAMILY[k],
                          "frozen_params": str({kk: vv for kk, vv in (q2.get(k) or q4.get(k)).items() if kk != "val_macro_f1_at_best"})}
                         for k in CANDS]), "q5_candidates")

# ----------------------------------------------------- (a) 5-fold CV on train
cv = StratifiedKFold(5, shuffle=True, random_state=SEED)
rows = []
for name, m in CANDS.items():
    r = cross_validate(clone(m), X_tr, y_tr, cv=cv, scoring=["f1_macro", "accuracy", "roc_auc"], n_jobs=1)
    rows.append({"model": name, "cv_macro_f1_mean": r["test_f1_macro"].mean(), "cv_macro_f1_std": r["test_f1_macro"].std(),
                 "cv_acc_mean": r["test_accuracy"].mean(), "cv_acc_std": r["test_accuracy"].std(),
                 "cv_auc_mean": r["test_roc_auc"].mean(), "cv_auc_std": r["test_roc_auc"].std(),
                 "fold_macro_f1": " ".join(f"{v:.3f}" for v in r["test_f1_macro"])})
    print(rows[-1])
cvt = pd.DataFrame(rows); save_table(cvt.drop(columns="fold_macro_f1"), "q5_cv")
cvt[["model", "fold_macro_f1"]].to_csv(TAB / "q5_cv_folds.csv", index=False)

# fit every candidate once on the training set; validation predictions
fitted, fit_t, inf_t, val_pred, val_score = {}, {}, {}, {}, {}
for name, m in CANDS.items():
    m = clone(m); t0 = time.perf_counter(); m.fit(X_tr, y_tr); fit_t[name] = time.perf_counter() - t0
    t0 = time.perf_counter(); val_pred[name] = m.predict(X_va); inf_t[name] = time.perf_counter() - t0
    val_score[name] = scores_of(m, X_va); fitted[name] = m
val = pd.DataFrame([{"model": k, **clf_metrics(y_va, val_pred[k], val_score[k])} for k in CANDS])

# --------------------------------------------- (b) controlled robustness study
# Scenario: measurement noise in numeric survey answers. For severity s the
# validation numeric column j receives N(0, (s*sd_train_j)^2); the SAME noise
# draws (3 seeds) are used for every model. Values are clipped to the observed
# training range, because e.g. negative hours are impossible in the survey.
SEV = [0.0, 0.1, 0.25, 0.5, 1.0, 2.0]
sd = X_tr[NUM_COLS].std(); lo = X_tr[NUM_COLS].min(); hi = X_tr[NUM_COLS].max()
base_noise = [np.random.RandomState(SEED + k).normal(size=(len(X_va), len(NUM_COLS))) for k in range(3)]
rob = []
for s in SEV:
    for k, E in enumerate(base_noise):
        Xc = X_va.copy()
        Xc[NUM_COLS] = (X_va[NUM_COLS].values + s * E * sd.values).clip(lo.values, hi.values)
        for name, m in fitted.items():
            rob.append({"scenario": "numeric noise", "severity": s, "seed": k, "model": name,
                        "macro_f1": f1_score(y_va, m.predict(Xc), average="macro")})
# diagnostic ablation (added after seeing the result above, reported as such):
# identical noise, but the two zero-inflated money columns are left clean
NOCAP = [c for c in NUM_COLS if c not in ("capital-gain", "capital-loss")]
jn = [NUM_COLS.index(c) for c in NOCAP]
for s in SEV:
    for k, E in enumerate(base_noise):
        Xc = X_va.copy()
        Xc[NOCAP] = (X_va[NOCAP].values + s * E[:, jn] * sd[NOCAP].values).clip(lo[NOCAP].values, hi[NOCAP].values)
        for name, m in fitted.items():
            rob.append({"scenario": "noise, capital cols clean", "severity": s, "seed": k, "model": name,
                        "macro_f1": f1_score(y_va, m.predict(Xc), average="macro")})
# how often do the boosted trees split on capital-gain at a tiny threshold?
gb_est = fitted["GradBoost"].named_steps["clf"]; cg = NUM_COLS.index("capital-gain")
thr = [t.tree_.threshold[t.tree_.feature == cg] for t in gb_est.estimators_.ravel()]
thr = np.concatenate(thr)
diag = {"gb_capgain_splits": int(len(thr)), "gb_capgain_splits_below_1000": int((thr < 1000).sum()),
        "share_val_capgain_zero": float((X_va["capital-gain"] == 0).mean())}
# second, complementary scenario: features missing completely at random at
# rate r (all 12 columns), handled by each pipeline's own training-fitted imputer
RATES = [0.0, 0.1, 0.2, 0.3, 0.5]
for r in RATES:
    for k in range(3):
        M = np.random.RandomState(SEED + 100 + k).rand(*X_va.shape) < r
        Xc = X_va.mask(M)
        for name, m in fitted.items():
            rob.append({"scenario": "missing features", "severity": r, "seed": k, "model": name,
                        "macro_f1": f1_score(y_va, m.predict(Xc), average="macro")})
rob = pd.DataFrame(rob); rob.to_csv(TAB / "q5_robustness_raw.csv", index=False)
rs_ = rob.groupby(["scenario", "model", "severity"]).macro_f1.agg(["mean", "std"]).reset_index()
piv = rs_[rs_.scenario == "numeric noise"].pivot(index="model", columns="severity", values="mean").reset_index()
piv.columns = ["model"] + [f"s={c}" for c in piv.columns[1:]]
save_table(piv, "q5_robustness_noise", float_fmt="%.3f")
piv2 = rs_[rs_.scenario == "missing features"].pivot(index="model", columns="severity", values="mean").reset_index()
piv2.columns = ["model"] + [f"r={c}" for c in piv2.columns[1:]]
save_table(piv2, "q5_robustness_missing", float_fmt="%.3f")
piv3 = rs_[rs_.scenario == "noise, capital cols clean"].pivot(index="model", columns="severity", values="mean").reset_index()
piv3.columns = ["model"] + [f"s={c}" for c in piv3.columns[1:]]
save_table(piv3, "q5_robustness_noise_nocap", float_fmt="%.3f")
fig, ax = plt.subplots(1, 3, figsize=(13, 3.3))
for i, (sc, xl) in enumerate([("numeric noise", "noise severity s (x training SD)"),
                              ("noise, capital cols clean", "severity s, capital-gain/loss left clean"),
                              ("missing features", "MCAR missing rate")]):
    for name in CANDS:
        d = rs_[(rs_.scenario == sc) & (rs_.model == name)]
        ax[i].errorbar(d.severity, d["mean"], yerr=d["std"], marker="o", ms=3, capsize=2, label=name)
    ax[i].set_xlabel(xl); ax[i].set_ylabel("validation macro-F1"); ax[i].set_title(f"Robustness: {sc}", fontsize=9)
ax[0].legend(fontsize=6)
fig.tight_layout(); fig.savefig(FIG / "q5_robustness.pdf")
# robustness score: mean macro-F1 retained across the non-zero noise severities
rob_score = {name: rs_[(rs_.scenario == "numeric noise") & (rs_.model == name) & (rs_.severity > 0)]["mean"].mean()
             for name in CANDS}
rob_drop = {name: rs_[(rs_.scenario == "numeric noise") & (rs_.model == name) & (rs_.severity == 0)]["mean"].iloc[0]
            - rs_[(rs_.scenario == "numeric noise") & (rs_.model == name) & (rs_.severity == 1.0)]["mean"].iloc[0]
            for name in CANDS}

# ----------------------------------------------- (c) paired bootstrap on validation
B = 5000
rk = val.sort_values("macro_f1", ascending=False).model.tolist()
pairs = [(rk[0], rk[1]), (rk[0], "LogReg") if rk[0] != "LogReg" else (rk[0], rk[2])]
rng = np.random.RandomState(SEED); n = len(y_va); yv = y_va.values
boot_rows, boot_draws = [], {}
idx = rng.randint(0, n, size=(B, n))     # same resamples for every pair
for a, b in pairs:
    pa, pb = val_pred[a], val_pred[b]
    obs = f1_score(yv, pa, average="macro") - f1_score(yv, pb, average="macro")
    d = np.array([f1_score(yv[i], pa[i], average="macro") - f1_score(yv[i], pb[i], average="macro") for i in idx])
    boot_draws[f"{a} - {b}"] = d
    boot_rows.append({"comparison": f"{a} - {b}", "observed_diff": obs, "ci_low_2.5": np.percentile(d, 2.5),
                      "ci_high_97.5": np.percentile(d, 97.5), "boot_sd": d.std(), "share_diff_le_0": (d <= 0).mean(),
                      "disagreement_rate": float(np.mean(pa != pb))})
boot = pd.DataFrame(boot_rows); save_table(boot, "q5_bootstrap")
fig, ax = plt.subplots(figsize=(5.5, 2.8))
for k, d in boot_draws.items():
    ax.hist(d, bins=60, alpha=.55, label=k)
ax.axvline(0, c="k", ls=":"); ax.set_xlabel("macro-F1 difference (validation, paired bootstrap)"); ax.legend(fontsize=7)
fig.tight_layout(); fig.savefig(FIG / "q5_bootstrap.pdf")

# ----------------------------------------------- (d) multi-criteria selection
# interpretability and implementation simplicity are ordinal judgements
# (0-1) fixed BEFORE looking at test data; rationale given in the report.
INTERP = {"LogReg": 1.0, "DecisionTree": 0.9, "CategoricalNB": 0.8, "AdaBoost": 0.5, "kNN": 0.4,
          "RandomForest": 0.3, "GradBoost": 0.3}
SIMPLE = {"LogReg": 1.0, "DecisionTree": 1.0, "kNN": 0.9, "CategoricalNB": 0.7, "RandomForest": 0.8,
          "AdaBoost": 0.7, "GradBoost": 0.7}
mc = pd.DataFrame({"model": list(CANDS)})
mc["val_macro_f1"] = mc.model.map(val.set_index("model").macro_f1)
mc["robust_mean_f1"] = mc.model.map(rob_score)
mc["fit_s"] = mc.model.map(fit_t); mc["predict_s"] = mc.model.map(inf_t)
mc["interpretability"] = mc.model.map(INTERP); mc["simplicity"] = mc.model.map(SIMPLE)
def minmax(s, higher_better=True):
    z = (s - s.min()) / (s.max() - s.min())
    return z if higher_better else 1 - z
crit = pd.DataFrame({"model": mc.model,
                     "performance": minmax(mc.val_macro_f1), "robustness": minmax(mc.robust_mean_f1),
                     "interpretability": mc.interpretability,
                     "cost": minmax(np.log10(mc.fit_s) + np.log10(mc.predict_s), higher_better=False),
                     "simplicity": mc.simplicity})
W_MAIN = {"performance": .40, "robustness": .20, "interpretability": .15, "cost": .15, "simplicity": .10}
SCHEMES = {
    "main (0.40/0.20/0.15/0.15/0.10)": W_MAIN,
    "performance only": {"performance": 1, "robustness": 0, "interpretability": 0, "cost": 0, "simplicity": 0},
    "equal weights": {k: .2 for k in W_MAIN},
    "interpretability-heavy": {"performance": .3, "robustness": .1, "interpretability": .4, "cost": .1, "simplicity": .1},
    "deployment/cost-heavy": {"performance": .3, "robustness": .15, "interpretability": .05, "cost": .4, "simplicity": .1},
    "robustness-heavy": {"performance": .3, "robustness": .5, "interpretability": .1, "cost": .05, "simplicity": .05},
}
K = list(W_MAIN)
sens_rows = []
for sname, w in SCHEMES.items():
    tot = crit[K].values @ np.array([w[k] for k in K])
    crit[f"score: {sname}"] = tot
    order = crit.model.values[np.argsort(-tot)]
    sens_rows.append({"weighting": sname, "winner": order[0], "runner_up": order[1],
                      "margin": np.sort(tot)[-1] - np.sort(tot)[-2]})
mc_tab = mc.merge(crit[["model"] + K + [f"score: {list(SCHEMES)[0]}"]], on="model")
save_table(mc_tab.rename(columns={f"score: {list(SCHEMES)[0]}": "weighted_score"}), "q5_multicriteria", float_fmt="%.3f")
sens = pd.DataFrame(sens_rows); save_table(sens, "q5_sensitivity", float_fmt="%.3f")
# random weights: Dirichlet(1,...,1) and local perturbation around the main weights
rng = np.random.RandomState(SEED)
Wr = rng.dirichlet(np.ones(len(K)), 5000)
win_r = pd.Series(crit.model.values[np.argmax(crit[K].values @ Wr.T, axis=0)]).value_counts(normalize=True)
Wl = np.clip(np.array([W_MAIN[k] for k in K]) * np.exp(rng.normal(0, .3, size=(5000, len(K)))), 1e-6, None)
Wl = Wl / Wl.sum(1, keepdims=True)
win_l = pd.Series(crit.model.values[np.argmax(crit[K].values @ Wl.T, axis=0)]).value_counts(normalize=True)
win = pd.DataFrame({"uniform_random_weights": win_r, "perturbed_main_weights(+-30%)": win_l}).fillna(0).reset_index(names="model")
save_table(win, "q5_weight_winners", float_fmt="%.3f")

# FROZEN selection rule (written before the test evaluation below):
#   selected = argmax weighted score under W_MAIN; ties -> higher val macro-F1.
selected = crit.assign(v=mc.val_macro_f1).sort_values([f"score: {list(SCHEMES)[0]}", "v"], ascending=False).model.iloc[0]

# ------------------------------------------------ (e) ONE final test evaluation
# Frozen hyper-parameters, refitted on train+validation (more data, nothing
# re-tuned), evaluated exactly once on the untouched test partition.
X_dev = pd.concat([X_tr, X_va]); y_dev = pd.concat([y_tr, y_va])
test_rows = []
test_pred = {}
for name, m in CANDS.items():
    m = clone(m).fit(X_dev, y_dev)
    p = m.predict(X_te); test_pred[name] = p
    test_rows.append({"model": name, "selected": name == selected, **clf_metrics(y_te, p, scores_of(m, X_te))})
test = pd.DataFrame(test_rows)
save_table(test[["model", "accuracy", "macro_f1", "recall_0", "recall_1", "precision_1", "f1_1", "roc_auc", "pr_auc"]],
           "q5_test")
# bootstrap CI for the selected model's test macro-F1 (uncertainty of the final number)
it = np.random.RandomState(SEED).randint(0, len(y_te), size=(2000, len(y_te))); yt = y_te.values
ci = np.percentile([f1_score(yt[i], test_pred[selected][i], average="macro") for i in it], [2.5, 97.5])
summary = {"selected_model": selected, "selected_test_macro_f1_ci95": ci, "fit_times_s": fit_t,
           "predict_times_s": inf_t, "robust_drop_s1": rob_drop, "pairs": pairs,
           "val_ranking": rk, "diag": diag, "test_ranking": test.sort_values("macro_f1", ascending=False).model.tolist()}
save_json(summary, "q5_summary")
print(cvt.to_string()); print(val[["model", "accuracy", "macro_f1", "roc_auc"]].to_string()); print(piv.to_string()); print(piv2.to_string()); print(piv3.to_string())
print(boot.to_string()); print(mc_tab.to_string()); print(sens.to_string()); print(win.to_string()); print(test.to_string()); print(summary)

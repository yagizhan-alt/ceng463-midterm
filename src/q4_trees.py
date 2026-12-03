"""Question 4 - decision tree, random forest, AdaBoost and gradient boosting
on the same Adult split and the same validation protocol as Question 2
(fit on train, select by validation macro-F1). Test data is not used."""
import itertools
import time
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.ensemble import AdaBoostClassifier, GradientBoostingClassifier, RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.metrics import f1_score
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier, export_text, plot_tree

from common import (SEED, NUM_COLS, CAT_COLS, adult_split, make_tree_preprocessor, clf_metrics,
                    scores_of, save_table, save_json, load_json, FIG, TAB)
from q2_classification_models import build as build_q2

X_tr, X_va, X_te, y_tr, y_va, y_te = adult_split()
del X_te, y_te
out = {}

prep = make_tree_preprocessor().fit(X_tr)        # fitted on training rows only
Z_tr, Z_va = prep.transform(X_tr), prep.transform(X_va)
fnames = prep.get_feature_names_out()
def mf1(y, p): return f1_score(y, p, average="macro")

# ------------------------------------------------------ (b) single tree
rows = []
for crit, d, leaf, ccp in itertools.product(["gini", "entropy"], [3, 5, 7, 9, 11, 13, None],
                                            [1, 5, 20, 50, 100], [0.0, 1e-4, 5e-4, 1e-3]):
    t = DecisionTreeClassifier(criterion=crit, max_depth=d, min_samples_leaf=leaf, ccp_alpha=ccp,
                               random_state=SEED).fit(Z_tr, y_tr)
    rows.append({"criterion": crit, "max_depth": d if d else 0, "min_samples_leaf": leaf, "ccp_alpha": ccp,
                 "train_macro_f1": mf1(y_tr, t.predict(Z_tr)), "val_macro_f1": mf1(y_va, t.predict(Z_va)),
                 "n_leaves": t.get_n_leaves()})
dt = pd.DataFrame(rows); dt.to_csv(TAB / "q4_dt_grid.csv", index=False)
best_dt = dt.sort_values(["val_macro_f1", "n_leaves"], ascending=[False, True]).iloc[0]
dt_params = dict(criterion=best_dt.criterion, max_depth=int(best_dt.max_depth) or None,
                 min_samples_leaf=int(best_dt.min_samples_leaf), ccp_alpha=float(best_dt.ccp_alpha))
crit_tab = dt.groupby("criterion").agg(best_val=("val_macro_f1", "max"), mean_val=("val_macro_f1", "mean"),
                                       best_train=("train_macro_f1", "max")).reset_index()
save_table(crit_tab, "q4_dt_criterion")
# depth effect at the best leaf/ccp setting, both criteria
sub = dt[(dt.min_samples_leaf == dt_params["min_samples_leaf"]) & (dt.ccp_alpha == 0.0)]
save_table(sub.pivot(index="max_depth", columns="criterion", values=["train_macro_f1", "val_macro_f1"]).reset_index()
           .set_axis(["max_depth", "train_entropy", "train_gini", "val_entropy", "val_gini"], axis=1), "q4_dt_depth")

small = DecisionTreeClassifier(max_depth=3, criterion="gini", random_state=SEED).fit(Z_tr, y_tr)
fig, ax = plt.subplots(figsize=(13, 5.5))
plot_tree(small, feature_names=fnames, class_names=["<=50K", ">50K"], filled=True, impurity=True,
          proportion=True, rounded=True, fontsize=7, ax=ax)
fig.tight_layout(); fig.savefig(FIG / "q4_small_tree.pdf")
(TAB / "q4_small_tree.txt").write_text(export_text(small, feature_names=list(fnames), show_weights=True))
out["small_tree_val_macro_f1"] = mf1(y_va, small.predict(Z_va))

# ------------------------------------------------------- (c) random forest
rf_rows = []
NT = [25, 50, 100, 200, 400]
for md, mfeat in itertools.product([8, 16, None], ["sqrt", 0.3, 0.6]):
    rf = RandomForestClassifier(n_estimators=max(NT), max_depth=md, max_features=mfeat, min_samples_leaf=1,
                                random_state=SEED, n_jobs=-1).fit(Z_tr, y_tr)
    P_tr = np.array([e.predict_proba(Z_tr)[:, 1] for e in rf.estimators_])
    P_va = np.array([e.predict_proba(Z_va)[:, 1] for e in rf.estimators_])
    for n in NT:   # an RF with the first n trees == average of their probabilities
        rf_rows.append({"max_depth": md if md else 0, "max_features": str(mfeat), "n_estimators": n,
                        "train_macro_f1": mf1(y_tr, P_tr[:n].mean(0) >= .5),
                        "val_macro_f1": mf1(y_va, P_va[:n].mean(0) >= .5)})
rfd = pd.DataFrame(rf_rows); rfd.to_csv(TAB / "q4_rf_grid.csv", index=False)
best_rf = rfd.sort_values(["val_macro_f1", "n_estimators"], ascending=[False, True]).iloc[0]
rf_params = dict(n_estimators=int(best_rf.n_estimators), max_depth=int(best_rf.max_depth) or None,
                 max_features=best_rf.max_features if best_rf.max_features == "sqrt" else float(best_rf.max_features))
save_table(rfd[rfd.n_estimators == 200].drop(columns="n_estimators"), "q4_rf_table")

fig, ax = plt.subplots(1, 2, figsize=(9, 3))
for (md, mfeat), g in rfd.groupby(["max_depth", "max_features"]):
    ls = {0: "-", 16: "--", 8: ":"}[md]
    ax[0].plot(g.n_estimators, g.val_macro_f1, ls, marker="o", ms=3,
               label=f"depth={'None' if md == 0 else md}, mf={mfeat}")
ax[0].set_xscale("log"); ax[0].set_xlabel("number of trees"); ax[0].set_ylabel("validation macro-F1")
ax[0].legend(fontsize=5.5, ncol=2); ax[0].set_title("Random forest: validation macro-F1", fontsize=9)
g = rfd[rfd.n_estimators == 200]
for mfeat, gg in g.groupby("max_features"):
    gg = gg.sort_values("max_depth", key=lambda s: s.replace(0, 99))
    xs = [str(v) if v else "None" for v in gg.max_depth]
    ax[1].plot(xs, gg.train_macro_f1, "--o", ms=3, label=f"train mf={mfeat}")
    ax[1].plot(xs, gg.val_macro_f1, "-o", ms=3, label=f"val mf={mfeat}")
ax[1].set_xlabel("max_depth (200 trees)"); ax[1].legend(fontsize=6); ax[1].set_title("Train vs validation", fontsize=9)
fig.tight_layout(); fig.savefig(FIG / "q4_rf.pdf")

# tree correlation vs max_features (why randomised feature selection helps)
corr_rows = []
for mfeat in [1, "sqrt", 0.3, 0.6, 1.0]:
    rf = RandomForestClassifier(n_estimators=60, max_depth=None, max_features=mfeat, random_state=SEED,
                                n_jobs=-1).fit(Z_tr, y_tr)
    P = np.array([e.predict_proba(Z_va)[:, 1] for e in rf.estimators_])
    C = np.corrcoef(P); iu = np.triu_indices_from(C, 1)
    corr_rows.append({"max_features": str(mfeat), "mean_pairwise_corr": C[iu].mean(),
                      "single_tree_val_macro_f1": np.mean([mf1(y_va, p >= .5) for p in P]),
                      "forest_val_macro_f1": mf1(y_va, P.mean(0) >= .5)})
corr_tab = pd.DataFrame(corr_rows); save_table(corr_tab, "q4_rf_correlation")

# --------------------------------------------------- (d) boosting curves
boost_rows, curves = [], {}
for lr in [0.1, 0.5, 1.0]:
    ab = AdaBoostClassifier(estimator=DecisionTreeClassifier(max_depth=1), n_estimators=600, learning_rate=lr,
                            random_state=SEED).fit(Z_tr, y_tr)
    va_curve = [mf1(y_va, p) for p in ab.staged_predict(Z_va)]
    tr_curve = [mf1(y_tr, p) for p in ab.staged_predict(Z_tr)]
    curves[("AdaBoost", lr)] = (tr_curve, va_curve)
for lr in [0.05, 0.1, 0.3]:
    gb = GradientBoostingClassifier(n_estimators=600, learning_rate=lr, max_depth=3, random_state=SEED).fit(Z_tr, y_tr)
    va_curve = [mf1(y_va, p) for p in gb.staged_predict(Z_va)]
    tr_curve = [mf1(y_tr, p) for p in gb.staged_predict(Z_tr)]
    curves[("GradBoost", lr)] = (tr_curve, va_curve)
for (alg, lr), (trc, vac) in curves.items():
    for n in [25, 50, 100, 200, 400, 600]:
        boost_rows.append({"model": alg, "learning_rate": lr, "n_estimators": n,
                           "train_macro_f1": trc[n - 1], "val_macro_f1": vac[n - 1]})
bdf = pd.DataFrame(boost_rows); save_table(bdf, "q4_boosting_grid")
best_b = {}
for alg in ["AdaBoost", "GradBoost"]:
    cand = [(max(v[1]), -int(np.argmax(v[1])), lr, int(np.argmax(v[1])) + 1) for (a, lr), v in curves.items() if a == alg]
    s, _, lr, n = max(cand)
    best_b[alg] = {"learning_rate": lr, "n_estimators": n, "val_macro_f1_at_best": s}
fig, ax = plt.subplots(1, 2, figsize=(9, 3))
for i, alg in enumerate(["AdaBoost", "GradBoost"]):
    for (a, lr), (trc, vac) in curves.items():
        if a != alg: continue
        l, = ax[i].plot(range(1, 601), vac, label=f"val, lr={lr}")
        ax[i].plot(range(1, 601), trc, ls=":", c=l.get_color(), label=f"train, lr={lr}")
    ax[i].set_xscale("log"); ax[i].set_xlabel("number of estimators (boosting stages)"); ax[i].set_ylabel("macro-F1")
    ax[i].set_title(f"{alg}: macro-F1 vs stages", fontsize=9); ax[i].legend(fontsize=6)
    ax[i].set_ylim(.55, .85)
fig.tight_layout(); fig.savefig(FIG / "q4_boosting.pdf")

# -------------------------------------------- (a, e) finalized comparison
q2best = load_json("q2_best_params")
def tree_pipe(est): return Pipeline([("prep", make_tree_preprocessor()), ("clf", est)])
final = {
    "DecisionTree": tree_pipe(DecisionTreeClassifier(random_state=SEED, **dt_params)),
    "RandomForest": tree_pipe(RandomForestClassifier(random_state=SEED, n_jobs=-1, **rf_params)),
    "AdaBoost": tree_pipe(AdaBoostClassifier(estimator=DecisionTreeClassifier(max_depth=1), random_state=SEED,
                                             n_estimators=best_b["AdaBoost"]["n_estimators"],
                                             learning_rate=best_b["AdaBoost"]["learning_rate"])),
    "GradBoost": tree_pipe(GradientBoostingClassifier(max_depth=3, random_state=SEED,
                                                      n_estimators=best_b["GradBoost"]["n_estimators"],
                                                      learning_rate=best_b["GradBoost"]["learning_rate"])),
}
# strongest non-tree classifier of Q2 (by validation macro-F1)
q2val = pd.read_csv(TAB / "q2_final_val.csv")
ref = q2val[q2val.model != "Dummy"].sort_values("macro_f1", ascending=False).iloc[0]["model"]
final[f"{ref} (Q2 ref.)"] = build_q2(ref, **q2best[ref])
cmp_rows, fitted = [], {}
for name, m in final.items():
    t0 = time.perf_counter(); m.fit(X_tr, y_tr); t_fit = time.perf_counter() - t0
    t0 = time.perf_counter(); pred = m.predict(X_va); t_inf = time.perf_counter() - t0
    r = {"model": name, "fit_s": t_fit, "predict_val_s": t_inf}
    r.update(clf_metrics(y_va, pred, scores_of(m, X_va))); cmp_rows.append(r); fitted[name] = m
cmp = pd.DataFrame(cmp_rows)
save_table(cmp[["model", "accuracy", "macro_f1", "f1_1", "recall_1", "roc_auc", "pr_auc", "fit_s", "predict_val_s"]],
           "q4_comparison")

# feature importance: impurity (aggregated to original columns) vs permutation on VALIDATION
def aggregate(imp, names):
    s = pd.Series(imp, index=names); agg = {}
    for c in NUM_COLS + CAT_COLS:
        agg[c] = s[[n for n in names if n == c or n.startswith(c + "_")]].sum()
    return pd.Series(agg)
imp_rows = []
for name in ["RandomForest", "GradBoost"]:
    m = fitted[name]
    builtin = aggregate(m.named_steps["clf"].feature_importances_, m.named_steps["prep"].get_feature_names_out())
    pi = permutation_importance(m, X_va, y_va, scoring="f1_macro", n_repeats=10, random_state=SEED, n_jobs=-1)
    for c in NUM_COLS + CAT_COLS:
        j = list(X_va.columns).index(c)
        imp_rows.append({"model": name, "feature": c, "impurity_importance": builtin[c],
                         "perm_importance_mean": pi.importances_mean[j], "perm_importance_std": pi.importances_std[j]})
imp = pd.DataFrame(imp_rows); save_table(imp, "q4_importance")
fig, ax = plt.subplots(1, 2, figsize=(9, 3.2))
for i, name in enumerate(["RandomForest", "GradBoost"]):
    d = imp[imp.model == name].sort_values("impurity_importance")
    yy = np.arange(len(d))
    ax[i].barh(yy - .2, d.impurity_importance / d.impurity_importance.sum(), .4, label="impurity (train, normalised)")
    ax[i].barh(yy + .2, d.perm_importance_mean / d.perm_importance_mean.clip(lower=0).sum(), .4,
               xerr=d.perm_importance_std / d.perm_importance_mean.clip(lower=0).sum(), label="permutation (validation, normalised)")
    ax[i].set_yticks(yy); ax[i].set_yticklabels(d.feature, fontsize=7); ax[i].set_title(name, fontsize=9)
ax[0].legend(fontsize=6)
fig.tight_layout(); fig.savefig(FIG / "q4_importance.pdf")

# Misleading importance case 1: a pure-noise continuous column and a pure-noise
# high-cardinality categorical column are appended; impurity importance rewards them
rs = np.random.RandomState(SEED)
Xn_tr = X_tr.assign(noise_cont=rs.normal(size=len(X_tr)), noise_id=rs.randint(0, 500, len(X_tr)).astype(float))
Xn_va = X_va.assign(noise_cont=rs.normal(size=len(X_va)), noise_id=rs.randint(0, 500, len(X_va)).astype(float))
from sklearn.compose import ColumnTransformer
from common import _cat_pipe
from sklearn.impute import SimpleImputer
pn = ColumnTransformer([("num", SimpleImputer(strategy="median"), NUM_COLS + ["noise_cont", "noise_id"]),
                        ("cat", _cat_pipe(), CAT_COLS)], verbose_feature_names_out=False)
rfn = Pipeline([("prep", pn), ("clf", RandomForestClassifier(n_estimators=200, max_features="sqrt", random_state=SEED,
                                                              n_jobs=-1))]).fit(Xn_tr, y_tr)
bi = aggregate(rfn.named_steps["clf"].feature_importances_, rfn.named_steps["prep"].get_feature_names_out()) \
    if False else pd.Series(rfn.named_steps["clf"].feature_importances_, index=rfn.named_steps["prep"].get_feature_names_out())
pin = permutation_importance(rfn, Xn_va, y_va, scoring="f1_macro", n_repeats=10, random_state=SEED, n_jobs=-1)
noise_tab = pd.DataFrame({"feature": ["noise_cont", "noise_id", "age", "education-num", "hours-per-week"]})
noise_tab["impurity_importance"] = [bi[f] for f in noise_tab.feature]
noise_tab["impurity_rank_of_%d" % len(bi)] = [int((bi > bi[f]).sum()) + 1 for f in noise_tab.feature]
noise_tab["perm_importance_val"] = [pin.importances_mean[list(Xn_va.columns).index(f)] for f in noise_tab.feature]
save_table(noise_tab, "q4_importance_noise")

# Misleading importance case 2: correlated / redundant predictors share credit.
# Permute relationship and marital-status separately and jointly.
m = fitted["GradBoost"]; base = mf1(y_va, m.predict(X_va)); rs = np.random.RandomState(SEED)
def drop_after_perm(cols, reps=10):
    ds = []
    for _ in range(reps):
        Xp = X_va.copy(); perm = rs.permutation(len(Xp))
        for c in cols: Xp[c] = Xp[c].values[perm]      # same permutation -> joint shuffle
        ds.append(base - mf1(y_va, m.predict(Xp)))
    return np.mean(ds), np.std(ds)
grp = []
for cols in [["relationship"], ["marital-status"], ["sex"], ["relationship", "marital-status"],
             ["relationship", "marital-status", "sex"]]:
    mu, sd = drop_after_perm(cols); grp.append({"permuted_columns": " + ".join(cols), "macro_f1_drop": mu, "std": sd})
save_table(pd.DataFrame(grp), "q4_importance_grouped")

params = {"DecisionTree": dt_params, "RandomForest": rf_params, "AdaBoost": best_b["AdaBoost"],
          "GradBoost": best_b["GradBoost"], "reference": ref}
save_json(params, "q4_best_params"); save_json(out, "q4_summary")
print(crit_tab.to_string()); print(best_dt); print(rf_params); print(corr_tab.to_string()); print(best_b)
print(cmp.to_string()); print(imp.to_string()); print(noise_tab.to_string()); print(pd.DataFrame(grp).to_string())

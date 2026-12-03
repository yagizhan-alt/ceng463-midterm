"""Turn the CSV results into compact booktabs LaTeX tables for the report.
No numbers are typed by hand: every table in the report is generated here
from results/tables/*.csv."""
import ast
import json
import pandas as pd
from common import TAB, RES

OUT = TAB / "tex"; OUT.mkdir(exist_ok=True)


def esc(s):
    s = str(s)
    if "$" in s or "\\" in s:
        return s
    return (str(s).replace("\\", "\\textbackslash{}").replace("_", "\\_").replace("%", "\\%")
            .replace("&", "\\&").replace("#", "\\#").replace("<=", "$\\le$").replace(">", "$>$")
            .replace("<", "$<$"))


def tex(df, name, fmt=None, align=None, header=None):
    fmt = fmt or {}
    cols = list(df.columns)
    align = align or ("l" + "r" * (len(cols) - 1))
    lines = [f"\\begin{{tabular}}{{{align}}}", "\\toprule",
             " & ".join(esc(h) for h in (header or cols)) + " \\\\", "\\midrule"]
    for _, r in df.iterrows():
        cells = []
        for c in cols:
            v = r[c]
            if c in fmt and pd.notna(v) and not isinstance(v, str):
                cells.append(fmt[c].format(int(v) if fmt[c].endswith('d}') else v))
            elif isinstance(v, float):
                cells.append("--" if pd.isna(v) else f"{v:.3f}")
            else:
                cells.append(esc(v))
        lines.append(" & ".join(cells) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    (OUT / f"{name}.tex").write_text("\n".join(lines) + "\n")


r = lambda n: pd.read_csv(TAB / f"{n}.csv")

# Q1
a = r("q1_audit")
a["missing"] = a.apply(lambda x: f"{int(x.missing)} ({x.missing_pct:.1f}\\%)", axis=1)
a["extreme_3IQR"] = a["extreme_3IQR"].map(lambda v: "--" if pd.isna(v) else f"{int(v)}")
tex(a[["column", "type", "missing", "unique", "range_or_mode", "extreme_3IQR", "note"]], "q1_audit",
    header=["column", "type", "missing", "unique", "range / mode", "$>3$IQR", "note"])
s = r("q1_stratification")
tex(s, "q1_strat", fmt={c: "{:.3f}" for c in s.columns if "dev" in c} | {"n": "{:,}"},
    header=["n", "sampling", "train", "val", "test", "test max", "test p95"])
l = r("q1_leakage_summary")
l["cv_invalid"] = l.apply(lambda x: f"{x.cv_invalid_mean:.3f} $\\pm$ {x.cv_invalid_std:.3f}", axis=1)
l["cv_valid"] = l.apply(lambda x: f"{x.cv_valid_mean:.3f} $\\pm$ {x.cv_valid_std:.3f}", axis=1)
l["held"] = l.apply(lambda x: f"{x.heldout_val_mean:.3f} $\\pm$ {x.heldout_val_std:.3f}", axis=1)
tex(l[["variant", "cv_invalid", "cv_valid", "held"]], "q1_leak",
    header=["features", "CV AUC, INVALID (select on all rows)", "CV AUC, valid (select in folds)", "held-out val. AUC"])

# Q2
f = r("q2_final_val"); p = r("q2_final_params").set_index("model").params
f.insert(1, "best hyper-parameters", f.model.map(p).map(lambda s: ", ".join(f"{k}={v}" for k, v in ast.literal_eval(s).items()) or "most\\_frequent"))
tex(f, "q2_final", fmt={c: "{:.3f}" for c in f.columns if c not in ("model", "best hyper-parameters")},
    align="llrrrrrrrrrr",
    header=["model", "best hyper-parameters", "Acc", "Macro-F1", "P$_0$", "R$_0$", "F1$_0$", "P$_1$", "R$_1$", "F1$_1$", "ROC-AUC", "PR-AUC"])
c = r("q2_confusion"); tex(c, "q2_confusion", fmt={k: "{:,.0f}" for k in ["tn", "fp", "fn", "tp"]},
                           header=["model", "TN", "FP", "FN", "TP"])
lt = r("q2_tuning_logreg")
lt["C"] = lt.params.map(lambda s: ast.literal_eval(s)["C"]); lt["class_weight"] = lt.params.map(lambda s: str(ast.literal_eval(s)["class_weight"]))
tex(lt[["C", "class_weight", "accuracy", "macro_f1", "recall_1", "roc_auc"]], "q2_tune_lr",
    fmt={"C": "{:g}"}, header=["C", "class\\_weight", "Acc", "Macro-F1", "Recall $>$50K", "ROC-AUC"])
nb = r("q2_tuning_nb"); tex(nb, "q2_tune_nb", fmt={"alpha": "{:g}"}, header=["alpha $\\backslash$ bins"] + list(nb.columns[1:]))
kn = r("q2_tuning_knn"); tex(kn, "q2_tune_knn", fmt={"k": "{:d}"})
im = r("q2_imbalance")
tex(im, "q2_imb", fmt={c: "{:.3f}" for c in im.columns if c not in ("intervention", "fn", "fp")} | {"fn": "{:,.0f}", "fp": "{:,.0f}"},
    header=["intervention", "Acc", "Macro-F1", "Recall$_0$", "Recall$_1$", "Prec$_1$", "F1$_1$", "FN", "FP"])
e = r("q2_error_examples")
e = e.rename(columns={"education-num": "edu", "marital-status": "marital", "relationship": "rel.", "capital-gain": "cap.gain",
                      "capital-loss": "cap.loss", "hours-per-week": "hrs", "p_pos": "P($>$50K)"})
e["marital"] = e["marital"].str.replace("Married-civ-spouse", "Married-civ").str.replace("Never-married", "Never-m.")
tex(e.drop(columns=["workclass"]), "q2_errors", fmt={"P($>$50K)": "{:.2f}", "row": "{:d}"},
    header=["row", "kind", "age", "edu", "marital", "occupation", "rel.", "sex", "cap.gain", "cap.loss", "hrs", "P($>$50K)"])
pr = r("q2_error_profile"); tex(pr, "q2_profile", fmt={"n": "{:,.0f}"},
                                header=["group", "n", "married-civ", "edu-num", "age", "hours", "cap.gain$>$0", "occ. missing", "female"])
sg = r("q2_subgroup"); tex(sg, "q2_subgroup", fmt={"n": "{:,.0f}"}, header=["marital-status", "n", "positive rate", "accuracy", "recall($>$50K)"])

# Q3
m = r("q3_models")
m["best_params"] = m.best_params.str.replace("np.float64(", "").str.replace(")", "").str.replace("{", "").str.replace("}", "").str.replace("'", "")
m["best_params"] = m.best_params.str.replace(r"(\d+\.\d{2})\d+", r"\1", regex=True)
for k in ["cv_RMSE", "cv_RMSE_std", "cv_train_RMSE", "val_MAE", "val_RMSE"]:
    m[k] = m[k] / 1000
tex(m, "q3_models", fmt={k: "{:.1f}" for k in ["cv_RMSE", "cv_RMSE_std", "cv_train_RMSE", "val_MAE", "val_RMSE"]} | {"val_R2": "{:.3f}"},
    align="llrrrrrr",
    header=["model", "selected hyper-params", "CV RMSE", "CV sd", "CV-train RMSE", "val MAE", "val RMSE", "val $R^2$"])
cf = r("q3_coefficients"); cf[["OLS", "Ridge", "Lasso"]] /= 1000
tex(cf, "q3_coef", fmt={k: "{:.1f}" for k in ["OLS", "Ridge", "Lasso"]})
cb = r("q3_coef_bootstrap"); cb.iloc[:, 1:] /= 1000
tex(cb, "q3_coefboot", fmt={k: "{:.1f}" for k in cb.columns[1:]},
    header=["feature", "OLS mean", "OLS sd", "Ridge($\\alpha$=100) mean", "sd", "Lasso mean", "sd"])
pd_ = r("q3_poly_degree")
for k in ["train_RMSE", "val_RMSE", "ridge_train_RMSE", "ridge_val_RMSE"]:
    pd_[k] = pd_[k] / 1000
tex(pd_, "q3_poly", fmt={"degree": "{:d}", "n_features": "{:,d}", "ridge_alpha": "{:g}"} |
    {k: "{:.1f}" for k in ["train_RMSE", "val_RMSE", "ridge_train_RMSE", "ridge_val_RMSE"]},
    header=["degree", "\\#features", "OLS train", "OLS val", "Ridge $\\alpha$ (CV)", "Ridge train", "Ridge val"])
br = r("q3_big_residuals")
br = br.drop(columns=["households"]).rename(columns={"housing_median_age": "age", "median_income": "income",
                                                     "rooms_per_hh": "rooms/hh", "pop_per_hh": "pop/hh",
                                                     "ocean_proximity": "ocean", "median_house_value": "actual"})
for k in ["actual", "pred", "resid"]:
    br[k] = br[k] / 1000
tex(br, "q3_resid", fmt={"row": "{:d}", "longitude": "{:.2f}", "latitude": "{:.2f}", "age": "{:.0f}", "income": "{:.2f}",
                         "rooms/hh": "{:.1f}", "pop/hh": "{:.1f}", "actual": "{:.0f}", "pred": "{:.0f}", "resid": "{:+.0f}"})
t3 = r("q3_test"); t3["MAE"] /= 1000; t3["RMSE"] /= 1000
tex(t3, "q3_test", fmt={"MAE": "{:.1f}", "RMSE": "{:.1f}", "R2": "{:.3f}"}, header=["model", "test MAE (k\\$)", "test RMSE (k\\$)", "test $R^2$"])

# Q4
tex(r("q4_dt_depth").replace({"max_depth": {0: "None"}}).astype({"max_depth": str}), "q4_depth",
    header=["max\\_depth", "train entropy", "train gini", "val entropy", "val gini"])
rt = r("q4_rf_table"); rt["max_depth"] = rt.max_depth.replace(0, "None").astype(str)
tex(rt, "q4_rf", header=["max\\_depth", "max\\_features", "train Macro-F1", "val Macro-F1"])
tex(r("q4_rf_correlation"), "q4_rfcorr", header=["max\\_features", "mean pairwise corr.", "single-tree val F1", "forest val F1"])
bg = r("q4_boosting_grid"); bg = bg[bg.n_estimators.isin([50, 200, 600])]
bgp = bg.pivot_table(index=["model", "learning_rate"], columns="n_estimators", values="val_macro_f1").reset_index()
bgp.columns = ["model", "lr"] + [f"n={c}" for c in bgp.columns[2:]]
tex(bgp, "q4_boost", fmt={"lr": "{:g}"})
cp = r("q4_comparison")
tex(cp, "q4_cmp", fmt={"fit_s": "{:.2f}", "predict_val_s": "{:.3f}"},
    header=["model", "Acc", "Macro-F1", "F1$_1$", "Recall$_1$", "ROC-AUC", "PR-AUC", "fit (s)", "predict val (s)"])
ip = r("q4_importance")
ipw = ip.pivot(index="feature", columns="model", values=["impurity_importance", "perm_importance_mean"])
ipw.columns = [f"{b} {'impurity' if a.startswith('imp') else 'perm.'}" for a, b in ipw.columns]
ipw = ipw.reset_index().sort_values("GradBoost perm.", ascending=False)
tex(ipw[["feature", "RandomForest impurity", "RandomForest perm.", "GradBoost impurity", "GradBoost perm."]], "q4_imp",
    header=["feature", "RF impurity", "RF perm. (val)", "GB impurity", "GB perm. (val)"])
tex(r("q4_importance_noise"), "q4_impnoise", fmt={"impurity_rank_of_83": "{:d}"},
    header=["feature", "impurity imp.", "impurity rank (of 83)", "perm. imp. (val)"])
tex(r("q4_importance_grouped"), "q4_impgroup", header=["permuted together", "Macro-F1 drop", "sd"])

# Q5
cv = r("q5_cv")
cv["Macro-F1 (CV)"] = cv.apply(lambda x: f"{x.cv_macro_f1_mean:.3f} $\\pm$ {x.cv_macro_f1_std:.3f}", axis=1)
cv["Accuracy (CV)"] = cv.apply(lambda x: f"{x.cv_acc_mean:.3f} $\\pm$ {x.cv_acc_std:.3f}", axis=1)
cv["ROC-AUC (CV)"] = cv.apply(lambda x: f"{x.cv_auc_mean:.3f} $\\pm$ {x.cv_auc_std:.3f}", axis=1)
cand = r("q5_candidates").set_index("model")
cv.insert(1, "family", cv.model.map(cand.family))
tex(cv[["model", "family", "Macro-F1 (CV)", "Accuracy (CV)", "ROC-AUC (CV)"]], "q5_cv", align="llrrr")
cand = cand.reset_index()
cand["frozen_params"] = cand.frozen_params.map(lambda s: ", ".join(f"{k}={v}" for k, v in ast.literal_eval(s).items()))
tex(cand, "q5_cand", align="llp{9cm}", header=["model", "family", "frozen hyper-parameters"])
for n, lab in [("q5_robustness_noise", "rob_noise"), ("q5_robustness_noise_nocap", "rob_nocap"), ("q5_robustness_missing", "rob_miss")]:
    d = r(n); d.columns = ["model"] + [c.split("=")[1] for c in d.columns[1:]]
    tex(d, lab)
b = r("q5_bootstrap")
b["95% CI"] = b.apply(lambda x: f"[{x['ci_low_2.5']:.4f}, {x['ci_high_97.5']:.4f}]", axis=1)
tex(b[["comparison", "observed_diff", "95% CI", "boot_sd", "share_diff_le_0", "disagreement_rate"]], "q5_boot",
    fmt={"observed_diff": "{:+.4f}", "boot_sd": "{:.4f}", "share_diff_le_0": "{:.4f}", "disagreement_rate": "{:.3f}"},
    header=["A $-$ B", "observed $\\Delta$Macro-F1", "95\\% percentile CI", "bootstrap sd", "P*($\\Delta\\le0$)", "disagreement"])
mc = r("q5_multicriteria")
mc = mc[["model", "val_macro_f1", "robust_mean_f1", "fit_s", "predict_s", "performance", "robustness",
         "interpretability_x", "cost", "simplicity_x", "weighted_score"]].sort_values("weighted_score", ascending=False)
tex(mc, "q5_mc", fmt={"fit_s": "{:.2f}", "predict_s": "{:.3f}"},
    header=["model", "val F1", "robust F1", "fit s", "pred. s", "perf.", "robust.", "interp.", "cost", "simpl.", "score"])
tex(r("q5_sensitivity"), "q5_sens", header=["weighting scheme", "winner", "runner-up", "margin"])
tex(r("q5_weight_winners").sort_values("uniform_random_weights", ascending=False), "q5_win",
    header=["model", "win share, Dirichlet(1) weights", "win share, main weights $\\pm$30\\%"])
t = r("q5_test")
summary = json.loads((RES / "q5_summary.json").read_text())
t["model"] = t.model.map(lambda s: s + " $\\star$" if s == summary["selected_model"] else s)
tex(t, "q5_test", header=["model", "Acc", "Macro-F1", "Recall$_0$", "Recall$_1$", "Prec$_1$", "F1$_1$", "ROC-AUC", "PR-AUC"])
print("written", len(list(OUT.glob("*.tex"))), "tables")

# compact combined Q5 table for the page-limited main report
mcf = r("q5_multicriteria").set_index("model")
cvf = r("q5_cv").set_index("model")
tf = r("q5_test").set_index("model")
rows = []
for mdl in cvf.index:
    rows.append({"model": mdl + (" $\\star$" if mdl == summary["selected_model"] else ""),
                 "cv": f"{cvf.loc[mdl, 'cv_macro_f1_mean']:.3f} $\\pm$ {cvf.loc[mdl, 'cv_macro_f1_std']:.3f}",
                 "val": mcf.loc[mdl, "val_macro_f1"], "rob": mcf.loc[mdl, "robust_mean_f1"],
                 "score": mcf.loc[mdl, "weighted_score"], "tacc": tf.loc[mdl, "accuracy"],
                 "tf1": tf.loc[mdl, "macro_f1"], "trec": tf.loc[mdl, "recall_1"], "tauc": tf.loc[mdl, "roc_auc"],
                 "tpr": tf.loc[mdl, "pr_auc"]})
tex(pd.DataFrame(rows), "q5_combined",
    header=["model", "CV Macro-F1", "val Macro-F1", "noisy val F1", "criteria score", "test Acc", "test Macro-F1",
            "test Recall$_1$", "test ROC-AUC", "test PR-AUC"])

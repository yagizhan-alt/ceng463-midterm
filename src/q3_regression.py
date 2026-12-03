"""Question 3 - regression, regularisation and generalisation on the
California Housing data (1990 census block groups; 20,640 rows)."""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Lasso, LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GridSearchCV, KFold, learning_curve, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, PolynomialFeatures, StandardScaler
from sklearn.tree import DecisionTreeRegressor

from common import SEED, DATA, FIG, TAB, save_table, save_json

df = pd.read_csv(DATA / "housing.csv")
TARGET = "median_house_value"
RAW_NUM = ["longitude", "latitude", "housing_median_age", "total_rooms", "total_bedrooms",
           "population", "households", "median_income"]
CAT = ["ocean_proximity"]
out = {"shape": df.shape}

# ------------------------------------------------------------------ (a) audit
out["missing"] = df.isna().sum()[lambda s: s > 0].to_dict()
out["duplicates"] = int(df.duplicated().sum())
y_all = df[TARGET]
out["target_desc"] = y_all.describe().to_dict()
out["target_skew"] = float(y_all.skew())
out["target_capped_500001"] = int((y_all >= 500001).sum())
out["age_capped_52"] = int((df.housing_median_age == 52).sum())
out["income_capped_15"] = int((df.median_income >= 15).sum())
out["ocean_counts"] = df.ocean_proximity.value_counts().to_dict()

# split: 60/20/20, stratified on deciles of the target so that the capped
# upper tail is represented in every partition (stratification only fixes
# partition membership; nothing is learned from y here).
strat = pd.qcut(y_all, 10, labels=False)
idx = np.arange(len(df))
i_tmp, i_te = train_test_split(idx, test_size=.2, stratify=strat, random_state=SEED)
i_tr, i_va = train_test_split(i_tmp, test_size=.25, stratify=strat.iloc[i_tmp], random_state=SEED)
tr, va, te = df.iloc[i_tr], df.iloc[i_va], df.iloc[i_te]
X_tr, y_tr = tr.drop(columns=TARGET), tr[TARGET]
X_va, y_va = va.drop(columns=TARGET), va[TARGET]
X_te, y_te = te.drop(columns=TARGET), te[TARGET]
out["split_sizes"] = {"train": len(tr), "val": len(va), "test": len(te)}

# correlation audit on TRAINING rows only
corr = X_tr[RAW_NUM].assign(target=y_tr).corr()
corr.round(3).to_csv(TAB / "q3_corr.csv")
fig, ax = plt.subplots(figsize=(5.4, 4.4))
im = ax.imshow(corr.values, cmap="RdBu_r", vmin=-1, vmax=1)
ax.set_xticks(range(len(corr))); ax.set_xticklabels(corr.columns, rotation=60, ha="right", fontsize=7)
ax.set_yticks(range(len(corr))); ax.set_yticklabels(corr.columns, fontsize=7)
for i in range(len(corr)):
    for j in range(len(corr)):
        ax.text(j, i, f"{corr.values[i, j]:.2f}", ha="center", va="center", fontsize=5.5)
fig.colorbar(im, fraction=.04); ax.set_title("Pearson correlation (training rows)", fontsize=9)
fig.tight_layout(); fig.savefig(FIG / "q3_corr.pdf")
pairs = [(a, b, corr.loc[a, b]) for i, a in enumerate(RAW_NUM) for b in RAW_NUM[i + 1:] if abs(corr.loc[a, b]) > .8]
out["high_corr_pairs"] = [(a, b, round(float(c), 3)) for a, b, c in pairs]

# VIF on training rows (median-imputed) to quantify multicollinearity
Z = X_tr[RAW_NUM].fillna(X_tr[RAW_NUM].median())
Z = (Z - Z.mean()) / Z.std()
vif = {}
for c in RAW_NUM:
    others = Z.drop(columns=c)
    r2 = LinearRegression().fit(others, Z[c]).score(others, Z[c])
    vif[c] = 1 / (1 - r2)
out["vif"] = vif

fig, ax = plt.subplots(1, 2, figsize=(7, 2.6))
ax[0].hist(y_tr / 1000, bins=60, color="#2471a3"); ax[0].set_xlabel("median house value (k USD)")
ax[0].set_title("Target distribution (train)", fontsize=9)
ax[1].scatter(X_tr.median_income, y_tr / 1000, s=2, alpha=.25); ax[1].set_xlabel("median income (10k USD)")
ax[1].set_ylabel("k USD"); ax[1].set_title("Target vs strongest predictor", fontsize=9)
fig.tight_layout(); fig.savefig(FIG / "q3_target.pdf")

# ------------------------------------------------------------ preprocessing
def add_ratios(X):
    X = X.copy()
    X["rooms_per_household"] = X["total_rooms"] / X["households"]
    X["bedrooms_per_room"] = X["total_bedrooms"] / X["total_rooms"]
    X["population_per_household"] = X["population"] / X["households"]
    return X
NUM = RAW_NUM + ["rooms_per_household", "bedrooms_per_room", "population_per_household"]

def prep(scale=True):
    num_steps = [("impute", SimpleImputer(strategy="median"))]
    if scale:
        num_steps.append(("scale", StandardScaler()))
    ct = ColumnTransformer([("num", Pipeline(num_steps), NUM),
                            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CAT)],
                           verbose_feature_names_out=False)
    # ratio features are row-wise (no statistics learned) -> safe anywhere
    return Pipeline([("ratios", FunctionTransformer(add_ratios)), ("ct", ct)])

kf = KFold(5, shuffle=True, random_state=SEED)
RMSE = "neg_root_mean_squared_error"

def metrics(y, p):
    return {"MAE": mean_absolute_error(y, p), "RMSE": np.sqrt(mean_squared_error(y, p)), "R2": r2_score(y, p)}

# ------------------------------------------------ (b,d) models + tuning by CV
alphas_r = np.logspace(-3, 4, 29)
alphas_l = np.logspace(0, 5, 26)  # Lasso in USD units of the target needs larger alpha
searches = {
    "Dummy (mean)": (Pipeline([("p", prep()), ("m", DummyRegressor())]), {}),
    "OLS": (Pipeline([("p", prep()), ("m", LinearRegression())]), {}),
    "Ridge": (Pipeline([("p", prep()), ("m", Ridge())]), {"m__alpha": alphas_r}),
    "Lasso": (Pipeline([("p", prep()), ("m", Lasso(max_iter=50000))]), {"m__alpha": alphas_l}),
    "DecisionTree": (Pipeline([("p", prep(False)), ("m", DecisionTreeRegressor(random_state=SEED))]),
                     {"m__max_depth": [4, 6, 8, 10, 12, 15, None], "m__min_samples_leaf": [1, 5, 20, 50]}),
    "RandomForest": (Pipeline([("p", prep(False)), ("m", RandomForestRegressor(n_estimators=300, random_state=SEED, n_jobs=-1))]),
                     {"m__max_features": [0.33, 0.6, 1.0], "m__min_samples_leaf": [1, 3, 10]}),
}
fitted, rows, cvres = {}, [], {}
for name, (pipe, grid) in searches.items():
    gs = GridSearchCV(pipe, grid or {"m": [pipe.named_steps["m"]]}, cv=kf, scoring=RMSE,
                      return_train_score=True, n_jobs=1 if name == "RandomForest" else -1)
    gs.fit(X_tr, y_tr)
    fitted[name] = gs.best_estimator_; cvres[name] = pd.DataFrame(gs.cv_results_)
    i = gs.best_index_
    r = {"model": name, "best_params": str({k.replace("m__", ""): v for k, v in gs.best_params_.items() if k != "m"}),
         "cv_RMSE": -gs.cv_results_["mean_test_score"][i], "cv_RMSE_std": gs.cv_results_["std_test_score"][i],
         "cv_train_RMSE": -gs.cv_results_["mean_train_score"][i]}
    pv = gs.best_estimator_.predict(X_va)
    r.update({f"val_{k}": v for k, v in metrics(y_va, pv).items()})
    rows.append(r); print(r)
res = pd.DataFrame(rows)
save_table(res, "q3_models", float_fmt="%.3f")

# Ridge / Lasso CV curves and coefficient paths
fig, ax = plt.subplots(1, 3, figsize=(11, 3))
for name, alphas, a in [("Ridge", alphas_r, ax[0]), ("Lasso", alphas_l, ax[0])]:
    cr = cvres[name]
    a.errorbar(alphas, -cr.mean_test_score / 1000, yerr=cr.std_test_score / 1000, label=f"{name} CV", capsize=2)
a.set_xscale("log"); a.set_xlabel("alpha"); a.set_ylabel("CV RMSE (k USD)"); a.legend(fontsize=7)
a.set_title("5-fold CV error vs regularisation", fontsize=9)
feat_names = None
coef_paths = {}
for name, alphas, est, a in [("Ridge", alphas_r, Ridge, ax[1]), ("Lasso", alphas_l, lambda alpha: Lasso(alpha=alpha, max_iter=50000), ax[2])]:
    P = prep().fit(X_tr); Ztr = P.transform(X_tr)
    feat_names = P.named_steps["ct"].get_feature_names_out()
    C = np.array([est(alpha=al).fit(Ztr, y_tr).coef_ for al in alphas])
    coef_paths[name] = C
    for j, f in enumerate(feat_names):
        lw = 1.8 if f in ("total_rooms", "total_bedrooms", "households", "population") else .7
        a.plot(alphas, C[:, j] / 1000, lw=lw, label=f if lw > 1 else None)
    a.axvline(fitted[name].named_steps["m"].alpha, ls=":", c="k")
    a.set_xscale("log"); a.set_xlabel("alpha"); a.set_ylabel("coef (k USD per SD)")
    a.set_title(f"{name} coefficient path (dotted: CV choice)", fontsize=9)
ax[2].legend(fontsize=6)
fig.tight_layout(); fig.savefig(FIG / "q3_regularisation.pdf")

coef = pd.DataFrame({"feature": feat_names,
                     "OLS": fitted["OLS"].named_steps["m"].coef_,
                     "Ridge": fitted["Ridge"].named_steps["m"].coef_,
                     "Lasso": fitted["Lasso"].named_steps["m"].coef_})
save_table(coef, "q3_coefficients", float_fmt="%.0f")
out["lasso_zero_coefs"] = int((np.abs(coef.Lasso) < 1e-8).sum())
out["lasso_zero_names"] = coef.feature[np.abs(coef.Lasso) < 1e-8].tolist()
out["ridge_alpha"] = float(fitted["Ridge"].named_steps["m"].alpha)
out["lasso_alpha"] = float(fitted["Lasso"].named_steps["m"].alpha)
out["l2_norm"] = {k: float(np.linalg.norm(coef[k])) for k in ["OLS", "Ridge", "Lasso"]}

# Instability of OLS coefficients for correlated predictors: bootstrap the
# TRAINING set and look at the spread of the coefficients
rs = np.random.RandomState(SEED); boot = {"OLS": [], "Ridge": [], "Lasso": []}
Ptr = prep().fit(X_tr); Ztr = Ptr.transform(X_tr)
strong_alpha_r = 100.0
for b in range(50):
    ii = rs.randint(0, len(Ztr), len(Ztr))
    boot["OLS"].append(LinearRegression().fit(Ztr[ii], y_tr.values[ii]).coef_)
    boot["Ridge"].append(Ridge(alpha=strong_alpha_r).fit(Ztr[ii], y_tr.values[ii]).coef_)
    boot["Lasso"].append(Lasso(alpha=out["lasso_alpha"], max_iter=50000).fit(Ztr[ii], y_tr.values[ii]).coef_)
sel = [list(feat_names).index(f) for f in ["total_rooms", "total_bedrooms", "population", "households", "median_income"]]
bt = pd.DataFrame({"feature": [feat_names[j] for j in sel]})
for k in boot:
    B = np.array(boot[k])[:, sel]
    bt[f"{k}_mean"] = B.mean(0); bt[f"{k}_sd"] = B.std(0)
save_table(bt, "q3_coef_bootstrap", float_fmt="%.0f")

# --------------------------------------------- (c) under- / over-fitting
deg_rows = []
for d in [1, 2, 3, 4]:
    pipe = Pipeline([("p", prep()), ("poly", PolynomialFeatures(d, include_bias=False)),
                     ("sc", StandardScaler()), ("m", LinearRegression())])
    pipe.fit(X_tr, y_tr)
    nfeat = pipe.named_steps["poly"].n_output_features_
    deg_rows.append({"degree": d, "n_features": nfeat,
                     "train_RMSE": np.sqrt(mean_squared_error(y_tr, pipe.predict(X_tr))),
                     "val_RMSE": np.sqrt(mean_squared_error(y_va, pipe.predict(X_va)))})
    # same degree with Ridge (CV-chosen alpha on training folds)
    rp = GridSearchCV(Pipeline([("p", prep()), ("poly", PolynomialFeatures(d, include_bias=False)),
                                ("sc", StandardScaler()), ("m", Ridge())]),
                      {"m__alpha": np.logspace(-2, 3, 11)}, cv=kf, scoring=RMSE, n_jobs=-1).fit(X_tr, y_tr)
    deg_rows[-1]["ridge_alpha"] = rp.best_params_["m__alpha"]
    deg_rows[-1]["ridge_train_RMSE"] = np.sqrt(mean_squared_error(y_tr, rp.predict(X_tr)))
    deg_rows[-1]["ridge_val_RMSE"] = np.sqrt(mean_squared_error(y_va, rp.predict(X_va)))
deg = pd.DataFrame(deg_rows); save_table(deg, "q3_poly_degree", float_fmt="%.0f")

depth_rows = []
for dpt in list(range(1, 21)) + [25, 30]:
    m = Pipeline([("p", prep(False)), ("m", DecisionTreeRegressor(max_depth=dpt, random_state=SEED))]).fit(X_tr, y_tr)
    depth_rows.append({"depth": dpt, "train_RMSE": np.sqrt(mean_squared_error(y_tr, m.predict(X_tr))),
                       "val_RMSE": np.sqrt(mean_squared_error(y_va, m.predict(X_va)))})
depth = pd.DataFrame(depth_rows); depth.to_csv(TAB / "q3_tree_depth.csv", index=False)

fig, ax = plt.subplots(1, 3, figsize=(11, 3))
ax[0].plot(deg.degree, deg.train_RMSE / 1000, "o-", label="OLS train")
ax[0].plot(deg.degree, deg.val_RMSE / 1000, "o-", label="OLS validation")
ax[0].plot(deg.degree, deg.ridge_val_RMSE / 1000, "s--", label="Ridge(CV) validation")
ax[0].set_yscale("log"); ax[0].set_xlabel("polynomial degree"); ax[0].set_ylabel("RMSE (k USD, log)")
ax[0].legend(fontsize=7); ax[0].set_title("Complexity: polynomial degree", fontsize=9)
ax[1].plot(depth.depth, depth.train_RMSE / 1000, "o-", ms=3, label="train")
ax[1].plot(depth.depth, depth.val_RMSE / 1000, "o-", ms=3, label="validation")
ax[1].set_xlabel("tree max_depth"); ax[1].set_ylabel("RMSE (k USD)"); ax[1].legend(fontsize=7)
ax[1].set_title("Complexity: decision-tree depth", fontsize=9)
for name, colr in [("OLS", "#2471a3"), ("RandomForest", "#c0392b")]:
    sz, trs, vas = learning_curve(fitted[name], X_tr, y_tr, cv=kf, scoring=RMSE,
                                  train_sizes=np.linspace(.05, 1, 8), n_jobs=1 if name == "RandomForest" else -1)
    ax[2].plot(sz, -trs.mean(1) / 1000, "--", c=colr, label=f"{name} train")
    ax[2].plot(sz, -vas.mean(1) / 1000, "-", c=colr, label=f"{name} CV")
ax[2].set_xlabel("training examples"); ax[2].set_ylabel("RMSE (k USD)"); ax[2].legend(fontsize=7)
ax[2].set_title("Learning curves (5-fold CV on train)", fontsize=9)
fig.tight_layout(); fig.savefig(FIG / "q3_complexity.pdf")

# ------------------------------------------------- (e) residual analysis
best_name = res[res.model != "Dummy (mean)"].sort_values("cv_RMSE").iloc[0]["model"]
out["best_by_cv"] = best_name
fig, ax = plt.subplots(2, 2, figsize=(8, 6))
for row, name in enumerate(["Ridge", best_name]):
    p = fitted[name].predict(X_va); r = y_va - p
    ax[row, 0].scatter(y_va / 1000, p / 1000, s=3, alpha=.3); ax[row, 0].plot([0, 520], [0, 520], "k:")
    ax[row, 0].set_xlabel("actual (k USD)"); ax[row, 0].set_ylabel("predicted (k USD)")
    ax[row, 0].set_title(f"{name}: predicted vs actual (validation)", fontsize=9)
    ax[row, 1].scatter(p / 1000, r / 1000, s=3, alpha=.3); ax[row, 1].axhline(0, c="k", ls=":")
    ax[row, 1].set_xlabel("predicted (k USD)"); ax[row, 1].set_ylabel("residual (k USD)")
    ax[row, 1].set_title(f"{name}: residuals vs predicted", fontsize=9)
fig.tight_layout(); fig.savefig(FIG / "q3_residuals.pdf")

p = fitted[best_name].predict(X_va); r = y_va - p
big = va.assign(pred=p, resid=r, rooms_per_hh=va.total_rooms / va.households,
                pop_per_hh=va.population / va.households).loc[r.abs().sort_values(ascending=False).index[:8]]
big = big[["longitude", "latitude", "housing_median_age", "median_income", "households", "rooms_per_hh",
           "pop_per_hh", "ocean_proximity", TARGET, "pred", "resid"]]
save_table(big.reset_index(names="row"), "q3_big_residuals", float_fmt="%.2f")
out["val_resid_capped_share_top50"] = float((y_va.loc[r.abs().sort_values(ascending=False).index[:50]] >= 500001).mean())
out["val_mean_resid_capped"] = float(r[y_va >= 500001].mean())
out["val_mean_resid_uncapped"] = float(r[y_va < 500001].mean())
out["val_rmse_excluding_capped"] = float(np.sqrt(np.mean(r[y_va < 500001] ** 2)))

# ------------------- final, one-time test evaluation of the frozen models
test_rows = []
for name, m in fitted.items():
    test_rows.append({"model": name, **metrics(y_te, m.predict(X_te))})
save_table(pd.DataFrame(test_rows), "q3_test", float_fmt="%.3f")
save_json(out, "q3_summary")
print(res.to_string()); print(coef.to_string()); print(bt.to_string()); print(deg.to_string()); print(depth.to_string())
print(big.to_string()); print(pd.DataFrame(test_rows).to_string())
import json; print(json.dumps(out, indent=1, default=str))

# ======================================================================================
# BatteryGen AI / MoLeR code release
# File:    BatteryGen/Predictive model codes/Select 3 predictive models/screen_seven_models.py
# Purpose: Model screening for the paper: scores seven regressors with scaffold CV, screens all
#          21 pairs over blend weights, and picks the point-prediction pair and the
#          disagreement model.
# Run:     python screen_seven_models.py --dir . --out .
# ======================================================================================
"""
screen_seven_models.py
Screens 7 default-setting regressors (Extra Trees excluded) on scaffold CV and narrows them to:
    Model A + Model B  -> point-prediction pair (best weighted blend)
    Model C            -> third model for disagreement (uncertainty)

Selection rules (written down explicitly; the original zoo only printed the tables):
  1. Score every model on scaffold GroupKFold OOF predictions (also random KFold for reference).
  2. For each of the 21 pairs, scan weight wA = 0.00..1.00 (step 0.01) in LCE space,
     score in CE %, keep the weight with the lowest scaffold RMSE.
  3. Model A + B = the pair with the lowest scaffold RMSE.
  4. Model C = among the remaining models, the one whose 3-model SD has the highest Spearman
     with |error| of the A+B blend, subject to scaffold R2 > MIN_C_R2 (drops weak models).

Needs feature_cache.pkl and production_model.pkl (for the selected feature list) in --dir.
    pip install numpy pandas scipy scikit-learn joblib catboost lightgbm xgboost rdkit
    python screen_seven_models.py --dir /path/to/pkls --out /path/for/csv
Note: XGBoost uses the default settings from train.py (the original zoo cloned a saved model),
so its numbers can differ slightly from the original screening.
"""
import argparse, warnings
from itertools import combinations
from pathlib import Path
import joblib, numpy as np, pandas as pd
from scipy.stats import spearmanr
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR
from sklearn.kernel_ridge import KernelRidge
from sklearn.neural_network import MLPRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import GroupKFold, KFold
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
from catboost import CatBoostRegressor
from lightgbm import LGBMRegressor
import xgboost as xgb

warnings.filterwarnings("ignore")
RS, MAX_COV, N_SPLITS, MIN_C_R2 = 42, 3.0, 5, 0.0
GRID = np.round(np.arange(0.0, 1.0001, 0.01), 2)

fwd = lambda y: -np.log10(np.clip(1.0 - np.asarray(y, float) / 100.0, 1e-3, 1.0))   # LCE
inv = lambda z: 100.0 * (1.0 - np.power(10.0, -np.asarray(z, float)))
rmse = lambda y, p: float(np.sqrt(mean_squared_error(y, p)))

MODELS = {
    "XGBoost": lambda: xgb.XGBRegressor(n_estimators=500, max_depth=3, learning_rate=0.04, subsample=0.8,
                                        colsample_bytree=0.7, reg_lambda=3.0, tree_method="hist",
                                        random_state=42),
    "Random Forest": lambda: RandomForestRegressor(n_estimators=600, random_state=RS, n_jobs=-1),
    "CatBoost": lambda: CatBoostRegressor(iterations=700, depth=6, learning_rate=0.03, l2_leaf_reg=5.0,
                                          loss_function="RMSE", random_seed=RS, verbose=False,
                                          allow_writing_files=False, thread_count=-1),
    "LightGBM": lambda: LGBMRegressor(objective="regression", n_estimators=700, learning_rate=0.03,
                                      num_leaves=15, min_child_samples=15, subsample=0.85,
                                      colsample_bytree=0.80, reg_alpha=0.05, reg_lambda=2.0,
                                      random_state=RS, n_jobs=-1, verbosity=-1),
    "RBF-SVR": lambda: SVR(kernel="rbf", C=10.0, epsilon=0.10, gamma="scale"),
    "RBF-KernelRidge": lambda: KernelRidge(alpha=1.0, kernel="rbf"),
    "MLP": lambda: MLPRegressor(hidden_layer_sizes=(128, 64), alpha=1e-3, max_iter=2000, early_stopping=True,
                                validation_fraction=0.15, n_iter_no_change=50, random_state=RS),
}


def oof(builder, X, y, yt, g, split):
    it = GroupKFold(N_SPLITS).split(X, y, g) if split == "scaffold" \
        else KFold(N_SPLITS, shuffle=True, random_state=RS).split(X)
    p = np.zeros(len(y))
    for tr, te in it:
        sc = StandardScaler().fit(X[tr])
        p[te] = np.asarray(builder().fit(sc.transform(X[tr]), yt[tr]).predict(sc.transform(X[te]))).ravel()
    return p                                  # model (LCE) space


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--dir", default="."); ap.add_argument("--out", default=None)
    a = ap.parse_args(); d = Path(a.dir); out = Path(a.out) if a.out else d
    bundle = joblib.load(d / "production_model.pkl"); cache = joblib.load(d / "feature_cache.pkl")
    names = list(cache["feature_order"]); idx = [names.index(n) for n in bundle["feature_order"]]
    keep = np.asarray(cache["cov"], float) <= MAX_COV
    Xall = cache["X"].values if hasattr(cache["X"], "values") else np.asarray(cache["X"])
    X = np.asarray(Xall, float)[keep][:, idx]; y = np.asarray(cache["y"], float)[keep]
    g = np.asarray(cache["groups"], dtype=object)[keep]; yt = fwd(y)
    print(f"rows={len(y)} features={len(idx)} scaffold groups={len(set(g))}")

    P = {s: {} for s in ("scaffold", "random")}
    for s in P:
        for n, b in MODELS.items():
            P[s][n] = oof(b, X, y, yt, g, s); print(f"  {s:8s} {n:16s} done")

    # 1) single-model table
    rows = []
    for n in MODELS:
        ps, pr = inv(P["scaffold"][n]), inv(P["random"][n])
        rows.append(dict(Model=n, Scaf_R2=r2_score(y, ps), Scaf_RMSE=rmse(y, ps), Scaf_MAE=mean_absolute_error(y, ps),
                         Rand_R2=r2_score(y, pr), Rand_RMSE=rmse(y, pr)))
    single = pd.DataFrame(rows).sort_values("Scaf_RMSE").reset_index(drop=True)
    print("\n=== SCAFFOLD SINGLE-MODEL RANKING (default settings) ===\n", single.round(4).to_string(index=False))

    # 2) residual correlations (scaffold)
    resid = pd.DataFrame({n: y - inv(P["scaffold"][n]) for n in MODELS})
    corr = resid.corr()
    print("\n=== SCAFFOLD RESIDUAL CORRELATION ===\n", corr.round(3).to_string())

    # 3) pairwise weight scan
    prs = []
    for A, B in combinations(MODELS, 2):
        best = None
        for w in GRID:
            p = inv(w * P["scaffold"][A] + (1 - w) * P["scaffold"][B])
            cand = (rmse(y, p), -r2_score(y, p), mean_absolute_error(y, p), w)
            if best is None or cand[:3] < best[:3]:
                best = cand
        prs.append(dict(A=A, B=B, w_A=best[3], w_B=round(1 - best[3], 2), Scaf_RMSE=best[0], Scaf_R2=-best[1],
                        Scaf_MAE=best[2], Corr=corr.loc[A, B]))
    pairs = pd.DataFrame(prs).sort_values("Scaf_RMSE").reset_index(drop=True)
    print("\n=== TOP 10 PAIRS (scaffold RMSE) ===\n", pairs.head(10).round(4).to_string(index=False))
    top = pairs.iloc[0]; A, B, wA = top.A, top.B, top.w_A

    # 4) third-model screen
    blend = inv(wA * P["scaffold"][A] + (1 - wA) * P["scaffold"][B]); err = np.abs(y - blend)
    c_rows = []
    for C in MODELS:
        if C in (A, B):
            continue
        sd = np.std(np.vstack([inv(P["scaffold"][m]) for m in (A, B, C)]), axis=0)
        r2c = single.set_index("Model").loc[C, "Scaf_R2"]
        c_rows.append(dict(Model_C=C, Unc_vs_AbsErr_Spearman=float(spearmanr(sd, err).statistic),
                           C_Scaf_R2=r2c, eligible=r2c > MIN_C_R2))
    third = pd.DataFrame(c_rows).sort_values("Unc_vs_AbsErr_Spearman", ascending=False).reset_index(drop=True)
    print(f"\n=== THIRD-MODEL SCREEN for pair {A}+{B} ===\n", third.round(4).to_string(index=False))
    C = third[third.eligible].iloc[0]["Model_C"]

    print("\n" + "=" * 70 + f"\nSELECTED: point pair = {wA:.2f} {A} + {1 - wA:.2f} {B}"
          f"  (scaffold RMSE {top.Scaf_RMSE:.3f}, R2 {top.Scaf_R2:.3f})\n"
          f"          disagreement model C = {C}\n" + "=" * 70)
    for n, df in (("01_single", single), ("02_resid_corr", corr.reset_index()), ("03_pairs", pairs), ("04_third", third)):
        df.to_csv(out / f"screen_{n}.csv", index=False)


if __name__ == "__main__":
    main()

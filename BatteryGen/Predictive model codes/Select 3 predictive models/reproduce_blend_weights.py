# ======================================================================================
# BatteryGen AI / MoLeR code release
# File:    BatteryGen/Predictive model codes/Select 3 predictive models/reproduce_blend_weights.py
# Purpose: Reproduces the 0.79 CatBoost / 0.21 RBF-SVR blend weight scan
#          (blend_weight_scan.csv).
# Run:     python reproduce_blend_weights.py --dir . --out .
# ======================================================================================
"""
reproduce_blend_weights.py
Reproduces the 0.79 CatBoost / 0.21 RBF-SVR blend and shows how the weight depends on the criterion.

Needs (same folder, or pass --dir):  production_model.pkl  feature_cache.pkl
No molforge import needed: the LCE transform and max_cov=3.0 are inlined from target.py / transform.py.

    pip install numpy pandas scikit-learn scipy joblib catboost rdkit
    python reproduce_blend_weights.py --dir /path/to/pkls [--out /path/for/csv]
"""
import argparse, warnings
from pathlib import Path
import joblib, numpy as np, pandas as pd
from scipy.stats import spearmanr
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR
from sklearn.model_selection import GroupKFold, KFold
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
from catboost import CatBoostRegressor

warnings.filterwarnings("ignore")
RS, MAX_COV, N_SPLITS = 42, 3.0, 5
W_SCAFFOLD, W_RANDOM = 0.7, 0.3            # scaffold_weight / random_weight from best_hparams.pkl
GRID = np.round(np.arange(0.0, 1.0001, 0.01), 2)


def fwd(y):   # LCE: -log10(1 - y/100), as in transform.py
    return -np.log10(np.clip(1.0 - np.asarray(y, float) / 100.0, 1e-3, 1.0))


def inv(z):
    return 100.0 * (1.0 - np.power(10.0, -np.asarray(z, float)))


def metrics(y, p):
    return dict(R2=r2_score(y, p), RMSE=float(np.sqrt(mean_squared_error(y, p))),
                MAE=mean_absolute_error(y, p), Spearman=float(spearmanr(y, p).statistic))


def oof(X, y, yt, g, split, svr_params, cb_params):
    it = GroupKFold(N_SPLITS).split(X, y, g) if split == "scaffold" \
        else KFold(N_SPLITS, shuffle=True, random_state=RS).split(X)
    ps, pc = np.zeros(len(y)), np.zeros(len(y))
    for tr, te in it:
        sc = StandardScaler().fit(X[tr]); a, b = sc.transform(X[tr]), sc.transform(X[te])
        ps[te] = SVR(kernel="rbf", **svr_params).fit(a, yt[tr]).predict(b)
        pc[te] = CatBoostRegressor(**cb_params, loss_function="RMSE", random_seed=RS, verbose=False,
                                   allow_writing_files=False).fit(a, yt[tr]).predict(b)
    return ps, pc


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--dir", default="."); ap.add_argument("--out", default=None)
    a = ap.parse_args(); d = Path(a.dir); out = Path(a.out) if a.out else d
    bundle = joblib.load(d / "production_model.pkl")
    cache = joblib.load(d / "feature_cache.pkl")

    names = list(cache["feature_order"]); idx = [names.index(n) for n in bundle["feature_order"]]
    keep = np.asarray(cache["cov"], float) <= MAX_COV
    Xall = cache["X"].values if hasattr(cache["X"], "values") else np.asarray(cache["X"])
    X = np.asarray(Xall, float)[keep][:, idx]
    y = np.asarray(cache["y"], float)[keep]
    g = np.asarray(cache["groups"], dtype=object)[keep]
    yt = fwd(y)
    print(f"rows={len(y)}  features={len(idx)}  scaffold groups={len(set(g))}")

    res = {s: oof(X, y, yt, g, s, bundle["svr_params"], bundle["catboost_params"])
           for s in ("scaffold", "random")}

    # one row per CatBoost weight (SVR weight = 1 - w), blended in LCE space, scored in CE %
    rows = []
    for w in GRID:
        r = {"w_catboost": w, "w_svr": round(1 - w, 2)}
        for s, (ps, pc) in res.items():
            for k, v in metrics(y, inv(w * pc + (1 - w) * ps)).items():
                r[f"{s}_{k}"] = v
        r["combo_R2_0.7s+0.3r"] = W_SCAFFOLD * r["scaffold_R2"] + W_RANDOM * r["random_R2"]
        r["combo_RMSE_0.7s+0.3r"] = W_SCAFFOLD * r["scaffold_RMSE"] + W_RANDOM * r["random_RMSE"]
        r["combo_MAE_0.7s+0.3r"] = W_SCAFFOLD * r["scaffold_MAE"] + W_RANDOM * r["random_MAE"]
        rows.append(r)
    df = pd.DataFrame(rows)
    df.to_csv(out / "blend_weight_scan.csv", index=False)

    print("\nBest CatBoost weight by criterion (SVR gets 1 - w):")
    crit = [("scaffold RMSE (min)", "scaffold_RMSE", False), ("scaffold R2 (max)", "scaffold_R2", True),
            ("scaffold MAE (min)", "scaffold_MAE", False), ("random R2 (max)", "random_R2", True),
            ("0.7*R2_scaf + 0.3*R2_rand (max)  <-- gives 0.79", "combo_R2_0.7s+0.3r", True),
            ("0.7*RMSE_scaf + 0.3*RMSE_rand (min)", "combo_RMSE_0.7s+0.3r", False),
            ("0.7*MAE_scaf + 0.3*MAE_rand (min)", "combo_MAE_0.7s+0.3r", False)]
    for label, col, mx in crit:
        i = df[col].idxmax() if mx else df[col].idxmin()
        print(f"  {label:50s} w_catboost = {df.loc[i, 'w_catboost']:.2f}")

    r = df[df.w_catboost == 0.79].iloc[0]
    print("\nCheck at 0.79 / 0.21 vs values stored in the bundle:")
    for s in ("scaffold", "random"):
        for k in ("R2", "RMSE", "MAE", "Spearman"):
            print(f"  {s:8s} {k:8s} mine={r[f'{s}_{k}']:.6f}  stored={bundle[f'{s}_{k}']:.6f}")
    print(f"\nStored weights: catboost_w={bundle['catboost_w']}  svr_w={bundle['svr_w']}")
    print(f"Full scan saved -> {out / 'blend_weight_scan.csv'}")


if __name__ == "__main__":
    main()

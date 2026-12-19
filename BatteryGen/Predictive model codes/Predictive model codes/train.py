# ======================================================================================
# BatteryGen AI / MoLeR code release
# File:    BatteryGen/Predictive model codes/Predictive model codes/train.py
# Purpose: BatteryPred step 4: fits the final ensemble (0.21 RBF-SVR + 0.79 CatBoost for CE;
#          SVR/CatBoost/LightGBM spread for disagreement), saves production_model.pkl, and
#          provides predict() used by the design loop.
# Module:  batterygen.predictive.train  (after assembling the package; see BatteryGen/README.md)
# Run:     python -m batterygen.predictive.train
# ======================================================================================
"""
predictive/train.py
===================
FINAL BatteryGen production predictor.

FINAL ARCHITECTURE
------------------
Point CE prediction:
    0.21 * RBF-SVR + 0.79 * CatBoost

Uncertainty:
    standard deviation of the three CE predictions from:
        RBF-SVR
        CatBoost
        LightGBM

Important:
- The point-prediction blend is performed in BatteryGen target-transformed space.
- The blended value is then inverse-transformed back to CE.
- Uncertainty is calculated in original CE space.
- LightGBM does NOT contribute to the point prediction.
- LightGBM contributes only to three-model disagreement uncertainty.
- This uncertainty is model disagreement, not a calibrated 95% confidence interval.

Run:
    python -m batterygen.predictive.train

Requires:
    pip install lightgbm catboost
"""
import warnings
import argparse
import json
import numpy as np
import joblib
from batterygen.predictive.target import TARGET
from batterygen.predictive import paths, transform
from batterygen.predictive import features as F
RS = 42
FINAL_SVR_WEIGHT = 0.21
FINAL_CATBOOST_WEIGHT = 0.79

def _load_selected(C):
    names = list(C['feature_order'])
    if not paths.SELECTED.exists():
        raise SystemExit('No feature shortlist. Run: python -m batterygen.predictive.select')
    with open(paths.SELECTED, encoding='utf-8') as f:
        selected = json.load(f)['features']
    if not selected or len(set(selected)) != len(selected):
        raise ValueError('Selected features must be nonempty and unique')
    missing = set(selected) - set(names)
    if missing or len(set(names)) != len(names):
        raise ValueError(f'Invalid feature shortlist/cache; missing: {sorted(missing)}')
    selected = [name for name in names if name in selected]
    idx = [names.index(name) for name in selected]
    return (selected, idx)

def _rmse(y_true, y_pred):
    from sklearn.metrics import mean_squared_error
    return float(np.sqrt(mean_squared_error(y_true, y_pred)))

def _mae(y_true, y_pred):
    from sklearn.metrics import mean_absolute_error
    return float(mean_absolute_error(y_true, y_pred))

def _spearman(a, b):
    from scipy.stats import spearmanr
    value = spearmanr(a, b).statistic
    return float(value) if np.isfinite(value) else float('nan')

def _make_lgbm(params):
    from lightgbm import LGBMRegressor
    fixed = dict(objective='regression', random_state=RS, n_jobs=-1, verbosity=-1, subsample_freq=1)
    return LGBMRegressor(**{**params, **fixed})

def _make_svr(params):
    from sklearn.svm import SVR
    return SVR(**{**params, 'kernel': 'rbf', 'cache_size': 1000})

def _make_catboost(params):
    from catboost import CatBoostRegressor
    fixed = dict(loss_function='RMSE', random_seed=RS, verbose=False, allow_writing_files=False, thread_count=-1)
    return CatBoostRegressor(**{**params, **fixed})

def _default_params():
    lgbm_params = dict(n_estimators=700, learning_rate=0.03, num_leaves=15, max_depth=-1, min_child_samples=15, subsample=0.85, colsample_bytree=0.8, reg_alpha=0.05, reg_lambda=2.0, min_split_gain=0.0)
    svr_params = dict(C=10.0, epsilon=0.1, gamma='scale')
    catboost_params = dict(iterations=700, depth=6, learning_rate=0.03, l2_leaf_reg=5.0, random_strength=1.0, bagging_temperature=1.0, border_count=128)
    return (lgbm_params, svr_params, catboost_params)

def _oof_architecture(X, y, groups, lgbm_params, svr_params, catboost_params, split_type):
    from sklearn.preprocessing import StandardScaler
    from sklearn.model_selection import KFold, GroupKFold
    from sklearn.metrics import r2_score
    y_model = np.asarray(transform.forward(y), dtype=float)
    if split_type == 'scaffold':
        splitter = GroupKFold(n_splits=5)
        iterator = splitter.split(X, y_model, groups)
    elif split_type == 'random':
        splitter = KFold(n_splits=5, shuffle=True, random_state=RS)
        iterator = splitter.split(X)
    else:
        raise ValueError("split_type must be 'scaffold' or 'random'")
    p_lgbm_model = np.full(len(y), np.nan, dtype=float)
    p_svr_model = np.full(len(y), np.nan, dtype=float)
    p_cat_model = np.full(len(y), np.nan, dtype=float)
    for tr, te in iterator:
        scaler = StandardScaler().fit(X[tr])
        X_train = scaler.transform(X[tr])
        X_test = scaler.transform(X[te])
        lgbm = _make_lgbm(lgbm_params)
        svr = _make_svr(svr_params)
        catboost = _make_catboost(catboost_params)
        lgbm.fit(X_train, y_model[tr])
        svr.fit(X_train, y_model[tr])
        catboost.fit(X_train, y_model[tr])
        p_lgbm_model[te] = np.asarray(lgbm.predict(X_test), dtype=float).reshape(-1)
        p_svr_model[te] = np.asarray(svr.predict(X_test), dtype=float).reshape(-1)
        p_cat_model[te] = np.asarray(catboost.predict(X_test), dtype=float).reshape(-1)
    point_model = FINAL_SVR_WEIGHT * p_svr_model + FINAL_CATBOOST_WEIGHT * p_cat_model
    point_ce = np.asarray(transform.inverse(point_model), dtype=float)
    p_lgbm_ce = np.asarray(transform.inverse(p_lgbm_model), dtype=float)
    p_svr_ce = np.asarray(transform.inverse(p_svr_model), dtype=float)
    p_cat_ce = np.asarray(transform.inverse(p_cat_model), dtype=float)
    uncertainty = np.std(np.vstack([p_svr_ce, p_cat_ce, p_lgbm_ce]), axis=0)
    return {'R2': float(r2_score(y, point_ce)), 'RMSE': _rmse(y, point_ce), 'MAE': _mae(y, point_ce), 'Spearman': _spearman(y, point_ce), 'Uncertainty_Error_Spearman': _spearman(uncertainty, np.abs(y - point_ce)), 'pred': point_ce, 'unc': uncertainty, 'p_svr': p_svr_ce, 'p_catboost': p_cat_ce, 'p_lightgbm': p_lgbm_ce}

def _plot_importance(catboost, lgbm, names):
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        paths.FIG_DIR.mkdir(parents=True, exist_ok=True)
        cat_imp = np.asarray(catboost.get_feature_importance(), dtype=float)
        order = np.argsort(cat_imp)[::-1]
        labels = [names[i] for i in order]
        plt.figure(figsize=(9, 6))
        plt.barh(range(len(cat_imp)), cat_imp[order][::-1])
        plt.yticks(range(len(cat_imp)), labels[::-1], fontsize=8)
        plt.xlabel('CatBoost feature importance', fontweight='bold')
        plt.title(f'{TARGET.target_name} feature importance', fontweight='bold')
        plt.tight_layout()
        out = paths.FIG_DIR / '04_feature_importance_catboost.png'
        plt.savefig(out, dpi=300, bbox_inches='tight')
        plt.close()
        print(f'CatBoost feature-importance figure -> {out}')
        lgb_imp = np.asarray(lgbm.feature_importances_, dtype=float)
        order = np.argsort(lgb_imp)[::-1]
        labels = [names[i] for i in order]
        plt.figure(figsize=(9, 6))
        plt.barh(range(len(lgb_imp)), lgb_imp[order][::-1])
        plt.yticks(range(len(lgb_imp)), labels[::-1], fontsize=8)
        plt.xlabel('LightGBM feature importance', fontweight='bold')
        plt.title(f'{TARGET.target_name} auxiliary-model feature importance', fontweight='bold')
        plt.tight_layout()
        out = paths.FIG_DIR / '05_feature_importance_lightgbm.png'
        plt.savefig(out, dpi=300, bbox_inches='tight')
        plt.close()
        print(f'LightGBM feature-importance figure -> {out}')
    except Exception as e:
        print(f'Feature-importance figure skipped: {e}')

def main():
    from sklearn.preprocessing import StandardScaler
    ap = argparse.ArgumentParser()
    ap.add_argument('--cov', type=float, default=TARGET.max_cov)
    ap.add_argument('--gpu', action='store_true', help='accepted for compatibility; this final implementation uses CPU settings')
    args = ap.parse_args()
    print('=' * 92)
    print('STEP 4: TRAIN FINAL PRODUCTION MODEL')
    print('=' * 92)
    print('Point predictor : 0.21 RBF-SVR + 0.79 CatBoost')
    print('Uncertainty     : SD(RBF-SVR, CatBoost, LightGBM) in CE space')
    if args.gpu:
        print('Note: --gpu is ignored in this version; selected estimators use CPU settings.')
    if not np.isfinite(args.cov):
        raise ValueError('--cov must be finite')
    C = joblib.load(paths.FEATURE_CACHE)
    selected, idx = _load_selected(C)
    keep = np.asarray(C['cov'], dtype=float) <= args.cov
    X_full = C['X'].values if hasattr(C['X'], 'values') else np.asarray(C['X'])
    X = np.asarray(X_full[keep][:, idx], dtype=float)
    y = np.asarray(C['y'], dtype=float)[keep]
    groups = np.asarray(C['groups'], dtype=object)[keep]
    import pandas as pd
    if X.ndim != 2 or y.ndim != 1 or groups.shape != y.shape or (len(X) != len(y)):
        raise ValueError('Training arrays have incompatible shapes')
    if len(y) < 5 or not np.isfinite(X).all() or (not np.isfinite(y).all()) or (np.var(y) == 0):
        raise ValueError('Need at least 5 rows, finite features/targets and a varying target')
    if pd.isna(groups).any():
        raise ValueError('Scaffold labels contain missing values')
    yt_check = np.asarray(transform.forward(y), dtype=float)
    if yt_check.shape != y.shape or not np.isfinite(yt_check).all():
        raise ValueError('Target transformation produced invalid values')
    if len(set(groups)) < 5:
        raise SystemExit(f'Need at least 5 scaffold groups; found {len(set(groups))}')
    print(f'Rows              : {len(y)}')
    print(f'Selected features : {len(selected)}')
    print(f'Scaffold groups   : {len(set(groups))}')
    print(f'Target transform  : {TARGET.target_transform}')
    lgbm_params, svr_params, catboost_params = _default_params()
    if paths.HPARAMS.exists():
        hp = joblib.load(paths.HPARAMS)
        if all((key in hp for key in ('lgbm_params', 'svr_params', 'catboost_params'))):
            if hp.get('feature_order') is not None and hp['feature_order'] != selected:
                raise ValueError('Tuned settings use a different feature order; rerun tuning')
            if hp.get('target_transform') is not None and hp['target_transform'] != TARGET.target_transform:
                raise ValueError('Tuned settings use a different target transformation')
            lgbm_params = dict(hp['lgbm_params'])
            svr_params = dict(hp['svr_params'])
            catboost_params = dict(hp['catboost_params'])
            print('\nLoaded tuned LightGBM, RBF-SVR, and CatBoost hyperparameters from:')
            print(paths.HPARAMS)
        else:
            print('\nWARNING: existing best_hparams.pkl does not contain the new three-model parameters.')
            print('Using built-in defaults instead.')
    else:
        print('\nWARNING: best_hparams.pkl not found. Using built-in defaults.')
    print('\nOOF evaluation of fixed architecture (development diagnostics)...')
    random_metrics = _oof_architecture(X, y, groups, lgbm_params, svr_params, catboost_params, 'random')
    scaffold_metrics = _oof_architecture(X, y, groups, lgbm_params, svr_params, catboost_params, 'scaffold')
    print(f"RANDOM   | R²={random_metrics['R2']:.4f} | RMSE={random_metrics['RMSE']:.4f} | MAE={random_metrics['MAE']:.4f} | Spearman={random_metrics['Spearman']:.4f} | uncertainty/error rho={random_metrics['Uncertainty_Error_Spearman']:.4f}")
    print(f"SCAFFOLD | R²={scaffold_metrics['R2']:.4f} | RMSE={scaffold_metrics['RMSE']:.4f} | MAE={scaffold_metrics['MAE']:.4f} | Spearman={scaffold_metrics['Spearman']:.4f} | uncertainty/error rho={scaffold_metrics['Uncertainty_Error_Spearman']:.4f}")
    print('\nFitting all three final estimators on ALL retained rows...')
    y_model = np.asarray(transform.forward(y), dtype=float)
    scaler = StandardScaler().fit(X)
    X_scaled = scaler.transform(X)
    lgbm = _make_lgbm(lgbm_params)
    svr = _make_svr(svr_params)
    catboost = _make_catboost(catboost_params)
    lgbm.fit(X_scaled, y_model)
    svr.fit(X_scaled, y_model)
    catboost.fit(X_scaled, y_model)
    bundle = {'scaler': scaler, 'svr': svr, 'catboost': catboost, 'lgbm': lgbm, 'svr_w': FINAL_SVR_WEIGHT, 'catboost_w': FINAL_CATBOOST_WEIGHT, 'point_model_names': ['RBF-SVR', 'CatBoost'], 'uncertainty_model_names': ['RBF-SVR', 'CatBoost', 'LightGBM'], 'uncertainty_type': 'std_of_three_model_predictions_in_original_CE_space', 'feature_order': selected, 'feat_med': C['feat_med'], 'use_xtb': C.get('use_xtb', True), 'context_cols': list(TARGET.context_cols), 'train_fps': C['train_fps'], 'train_smiles': C['train_smiles'], 'scaffold_R2': round(float(scaffold_metrics['R2']), 6), 'scaffold_RMSE': round(float(scaffold_metrics['RMSE']), 6), 'scaffold_MAE': round(float(scaffold_metrics['MAE']), 6), 'scaffold_Spearman': round(float(scaffold_metrics['Spearman']), 6), 'scaffold_uncertainty_error_spearman': round(float(scaffold_metrics['Uncertainty_Error_Spearman']), 6), 'random_R2': round(float(random_metrics['R2']), 6), 'random_RMSE': round(float(random_metrics['RMSE']), 6), 'random_MAE': round(float(random_metrics['MAE']), 6), 'random_Spearman': round(float(random_metrics['Spearman']), 6), 'random_uncertainty_error_spearman': round(float(random_metrics['Uncertainty_Error_Spearman']), 6), 'y_range': [float(y.min()), float(y.max())], 'target_col': TARGET.target_col, 'target_name': TARGET.target_name, 'target_transform': TARGET.target_transform, 'architecture': '0.21 RBF-SVR + 0.79 CatBoost point prediction; LightGBM contributes to three-model disagreement uncertainty', 'lgbm_params': lgbm_params, 'svr_params': svr_params, 'catboost_params': catboost_params}
    paths.PRED_DIR.mkdir(parents=True, exist_ok=True)
    import os
    import tempfile
    model_path = paths.MODEL
    fd, tmp_name = tempfile.mkstemp(prefix='production_', suffix='.pkl', dir=model_path.parent)
    os.close(fd)
    try:
        joblib.dump(bundle, tmp_name)
        os.replace(tmp_name, model_path)
    finally:
        if os.path.exists(tmp_name):
            os.remove(tmp_name)
    print(f'\nSaved FINAL production model -> {paths.MODEL}')
    _plot_importance(catboost, lgbm, selected)
    print('\n' + '=' * 92)
    print('FINAL PRODUCTION MODEL COMPLETE')
    print('=' * 92)
    print(f'Point CE           = {FINAL_SVR_WEIGHT:.2f} * RBF-SVR + {FINAL_CATBOOST_WEIGHT:.2f} * CatBoost')
    print('Uncertainty        = SD(RBF-SVR, CatBoost, LightGBM)')
    print(f"Scaffold R²        = {scaffold_metrics['R2']:.4f}")
    print(f"Scaffold RMSE      = {scaffold_metrics['RMSE']:.4f}")
    print(f"Scaffold MAE       = {scaffold_metrics['MAE']:.4f}")
    print(f"Uncertainty rho    = {scaffold_metrics['Uncertainty_Error_Spearman']:.4f}")
    print(f'Production bundle  = {paths.MODEL}')

def load_production():
    if not paths.MODEL.exists():
        raise SystemExit('No production model. Run: python -m batterygen.predictive.features && python -m batterygen.predictive.select && python -m batterygen.predictive.tune && python -m batterygen.predictive.train')
    bundle = joblib.load(paths.MODEL)
    required = {'scaler', 'svr', 'catboost', 'lgbm', 'feature_order', 'feat_med', 'train_fps'}
    missing = required - set(bundle)
    if missing:
        raise ValueError(f'Incompatible production model; missing {sorted(missing)}. Rerun train.')
    if bundle.get('target_transform') is not None and bundle['target_transform'] != TARGET.target_transform:
        raise ValueError('Production model target transformation differs from current settings')
    return bundle

def _feature_rows(bundle, smiles_list, context, compute_xtb, xtb_cache):
    from rdkit import Chem
    import os
    import tempfile
    from pathlib import Path
    if xtb_cache is None:
        xtb_cache = {}
    selected = bundle['feature_order']
    medians = bundle['feat_med']
    need_xtb = compute_xtb and any((col in F.XTB_COLS for col in selected))
    if need_xtb:
        todo = [s for s in dict.fromkeys(smiles_list) if s not in (xtb_cache or {})]
        if todo:
            from batterygen.grounding import xtb_label
            env = dict(os.environ)
            env.setdefault('OMP_NUM_THREADS', '4')
            scratch = Path(tempfile.mkdtemp(prefix='xtb_pred_'))
            for s in todo:
                mol = Chem.MolFromSmiles(s)
                charge = Chem.GetFormalCharge(mol) if mol else 0
                result = xtb_label.run_xtb(s, scratch, opt=False, charge=charge, timeout=120, env=env)
                xtb_cache[s] = {key: result.get(key) if result else None for key in ('homo', 'lumo', 'gap', 'dipole')}
    rows = []
    keep = []
    for s in smiles_list:
        rd = F.rdkit_features(s)
        if rd is None:
            continue
        feat = dict(rd)
        if need_xtb and (xtb_cache or {}).get(s):
            feat.update(F.xtb_derived(xtb_cache[s]))
        feat.update(context or {})
        vector = []
        for col in selected:
            try:
                value = float(feat.get(col, np.nan))
            except (TypeError, ValueError):
                value = np.nan
            if not np.isfinite(value):
                value = float(medians[col])
            if not np.isfinite(value):
                raise ValueError(f'No finite value or median for feature {col}')
            vector.append(value)
        rows.append(vector)
        keep.append(s)
    return (np.asarray(rows, dtype=float), keep)

def predict(bundle, smiles_list, context=None, compute_xtb=False, xtb_cache=None):
    from rdkit import Chem
    from rdkit.Chem import AllChem, DataStructs
    if xtb_cache is None:
        xtb_cache = {}
    smiles_list = list(smiles_list)
    if bundle.get('target_transform') is not None and bundle['target_transform'] != TARGET.target_transform:
        raise ValueError('Target transform differs from saved model')
    selected = bundle['feature_order']
    context = context or {col: float(bundle['feat_med'][col]) for col in bundle.get('context_cols', [])}
    X, keep = _feature_rows(bundle, smiles_list, context, compute_xtb, xtb_cache)
    if not keep:
        return {}
    X_scaled = bundle['scaler'].transform(X)
    p_svr_model = np.asarray(bundle['svr'].predict(X_scaled), dtype=float).reshape(-1)
    p_cat_model = np.asarray(bundle['catboost'].predict(X_scaled), dtype=float).reshape(-1)
    p_lgbm_model = np.asarray(bundle['lgbm'].predict(X_scaled), dtype=float).reshape(-1)
    svr_w = float(bundle.get('svr_w', FINAL_SVR_WEIGHT))
    catboost_w = float(bundle.get('catboost_w', FINAL_CATBOOST_WEIGHT))
    point_model = svr_w * p_svr_model + catboost_w * p_cat_model
    pred = np.asarray(transform.inverse(point_model), dtype=float)
    p_svr = np.asarray(transform.inverse(p_svr_model), dtype=float)
    p_cat = np.asarray(transform.inverse(p_cat_model), dtype=float)
    p_lgbm = np.asarray(transform.inverse(p_lgbm_model), dtype=float)
    if not np.isfinite(np.vstack([pred, p_svr, p_cat, p_lgbm])).all():
        raise ValueError('Model produced nonfinite CE predictions')
    uncertainty = np.std(np.vstack([p_svr, p_cat, p_lgbm]), axis=0)
    has_homo = 'xtb_HOMO' in selected
    homo_idx = selected.index('xtb_HOMO') if has_homo else None
    train_fps = [fp for fp in bundle['train_fps'] if fp is not None]
    output = {}
    for i, s in enumerate(keep):
        mol = Chem.MolFromSmiles(s)
        similarity = 0.0
        if mol is not None and train_fps:
            query_fp = AllChem.GetMorganFingerprintAsBitVect(mol, 2, 2048)
            similarity = float(max(DataStructs.BulkTanimotoSimilarity(query_fp, train_fps)))
        output[s] = {'pred': float(pred[i]), 'unc': float(uncertainty[i]), 'domain_sim': round(similarity, 3), 'xtb_homo': float(X[i, homo_idx]) if has_homo else float('nan'), 'pred_svr': float(p_svr[i]), 'pred_catboost': float(p_cat[i]), 'pred_lightgbm': float(p_lgbm[i])}
    return output
if __name__ == '__main__':
    main()

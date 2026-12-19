# ======================================================================================
# BatteryGen AI / MoLeR code release
# File:    BatteryGen/Predictive model codes/Predictive model codes/tune.py
# Purpose: BatteryPred step 3: Optuna tuning of RBF-SVR, CatBoost and LightGBM with the blend
#          fixed at 0.21 SVR / 0.79 CatBoost, maximizing 0.7 scaffold R2 + 0.3 random R2.
# Module:  batterygen.predictive.tune  (after assembling the package; see BatteryGen/README.md)
# Run:     python -m batterygen.predictive.tune
# ======================================================================================
"""
predictive/tune.py — BatteryGen fixed-ensemble hyperparameter tuning.
Point prediction: inverse(0.21 * SVR_transformed + 0.79 * CatBoost_transformed).
Disagreement: population SD of SVR, CatBoost and LightGBM in original CE units.
Each model is tuned independently for 0.7 scaffold R2 + 0.3 random R2 (configurable).
Weights are fixed; there is no blend-weight search or joint ensemble optimization.
Reported OOF scores are tuning diagnostics, not independent test performance.
Run: python -m batterygen.predictive.tune --trials 200
Dependencies: optuna scikit-learn scipy numpy pandas joblib lightgbm catboost matplotlib
"""
import warnings
import argparse
import json
import numpy as np
import pandas as pd
import joblib
from batterygen.predictive.target import TARGET
from batterygen.predictive import paths, transform
RS = 42
FINAL_SVR_WEIGHT = 0.21
FINAL_CATBOOST_WEIGHT = 0.79

def _selected_columns(C):
    names = list(C['feature_order'])
    with open(paths.SELECTED, encoding='utf-8') as f:
        sel = json.load(f)['features']
    if not sel or len(set(sel)) != len(sel):
        raise ValueError('Selected features must be nonempty and unique')
    missing = set(sel) - set(names)
    if missing:
        raise ValueError(f'Selected features absent from cache: {sorted(missing)}')
    if len(set(names)) != len(names):
        raise ValueError('Cache feature_order contains duplicates')
    sel = [n for n in names if n in sel]
    idx = [names.index(n) for n in sel]
    return (idx, sel)

def _rmse(y_true, y_pred):
    from sklearn.metrics import mean_squared_error
    return float(np.sqrt(mean_squared_error(y_true, y_pred)))

def _mae(y_true, y_pred):
    from sklearn.metrics import mean_absolute_error
    return float(mean_absolute_error(y_true, y_pred))

def _spearman(a, b):
    from scipy.stats import spearmanr
    v = spearmanr(a, b).statistic
    return float(v) if np.isfinite(v) else float('nan')

def _metric_dict(y_true, pred_model):
    from sklearn.metrics import r2_score
    pred_ce = np.asarray(transform.inverse(pred_model), dtype=float)
    return {'r2': float(r2_score(y_true, pred_ce)), 'rmse': _rmse(y_true, pred_ce), 'mae': _mae(y_true, pred_ce), 'spearman': _spearman(y_true, pred_ce)}

def _oof_model_predictions(X, yt, g, builder, split_type):
    from sklearn.preprocessing import StandardScaler
    from sklearn.model_selection import KFold, GroupKFold
    if split_type == 'scaffold':
        splitter = GroupKFold(n_splits=5)
        iterator = splitter.split(X, yt, g)
    elif split_type == 'random':
        splitter = KFold(n_splits=5, shuffle=True, random_state=RS)
        iterator = splitter.split(X)
    else:
        raise ValueError("split_type must be 'scaffold' or 'random'")
    pred = np.full(len(yt), np.nan, dtype=float)
    for tr, te in iterator:
        scaler = StandardScaler().fit(X[tr])
        Xtr = scaler.transform(X[tr])
        Xte = scaler.transform(X[te])
        model = builder()
        model.fit(Xtr, yt[tr])
        pred[te] = np.asarray(model.predict(Xte), dtype=float).reshape(-1)
    return pred

def _evaluate_model(X, y, yt, g, builder, w_scaf, w_rand):
    ps = _oof_model_predictions(X, yt, g, builder, 'scaffold')
    pr = _oof_model_predictions(X, yt, g, builder, 'random')
    ms = _metric_dict(y, ps)
    mr = _metric_dict(y, pr)
    combined = w_scaf * ms['r2'] + w_rand * mr['r2']
    return {'scaffold': ms, 'random': mr, 'combined': float(combined), 'scaffold_pred_model': ps, 'random_pred_model': pr}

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

def _run_study(name, objective, trials):
    import optuna
    sampler = optuna.samplers.TPESampler(seed=RS, multivariate=True, n_startup_trials=min(40, max(10, trials // 5)))
    study = optuna.create_study(direction='maximize', sampler=sampler, study_name=name)
    study.optimize(objective, n_trials=trials, show_progress_bar=True)
    return study

def _save_trials(study, filename):
    try:
        df = study.trials_dataframe(attrs=('number', 'value', 'params', 'user_attrs', 'state'))
        df.to_csv(paths.PRED_DIR / filename, index=False)
    except Exception as e:
        print(f'  Could not save {filename}: {e}')

def _plot_histories(studies):
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        paths.FIG_DIR.mkdir(parents=True, exist_ok=True)
        plt.figure(figsize=(9, 5.5))
        for name, study in studies.items():
            vals = [float(t.value) for t in study.trials if t.value is not None]
            if vals:
                plt.plot(np.maximum.accumulate(vals), linewidth=2.0, label=name)
        plt.xlabel('Optuna trial', fontweight='bold')
        plt.ylabel('Best combined CV R²', fontweight='bold')
        plt.title('LightGBM / RBF-SVR / CatBoost tuning history', fontweight='bold')
        plt.legend()
        plt.grid(alpha=0.3)
        plt.tight_layout()
        out = paths.FIG_DIR / '03_optuna_history_new_architecture.png'
        plt.savefig(out, dpi=300, bbox_inches='tight')
        plt.close()
        print(f'  Figure -> {out}')
    except Exception as e:
        print(f'  Tuning-history figure skipped: {e}')

def main():
    import optuna
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    ap = argparse.ArgumentParser()
    ap.add_argument('--trials', type=int, default=200, help='Optuna trials PER model')
    ap.add_argument('--scaffold_weight', type=float, default=0.7)
    ap.add_argument('--random_weight', type=float, default=0.3)
    ap.add_argument('--cov', type=float, default=TARGET.max_cov)
    args = ap.parse_args()
    tw = args.scaffold_weight + args.random_weight
    if args.trials < 1:
        raise ValueError('--trials must be positive')
    if not np.isfinite([args.scaffold_weight, args.random_weight, args.cov]).all():
        raise ValueError('Weights and cov must be finite')
    if args.scaffold_weight < 0 or args.random_weight < 0:
        raise ValueError('Objective weights must be nonnegative')
    if tw <= 0:
        raise ValueError('scaffold_weight + random_weight must be > 0')
    w_scaf = args.scaffold_weight / tw
    w_rand = args.random_weight / tw
    print('=' * 88)
    print('STEP 3: TUNE LIGHTGBM + RBF-SVR + CATBOOST')
    print('=' * 88)
    print(f'Objective weights: scaffold={w_scaf:.2f}, random={w_rand:.2f}')
    print(f'Optuna trials per model: {args.trials}')
    paths.PRED_DIR.mkdir(parents=True, exist_ok=True)
    C = joblib.load(paths.FEATURE_CACHE)
    if not paths.SELECTED.exists():
        raise SystemExit('No feature shortlist. Run: python -m batterygen.predictive.select')
    idx, sel = _selected_columns(C)
    keep = np.asarray(C['cov'], dtype=float) <= args.cov
    X_full = C['X'].values if hasattr(C['X'], 'values') else np.asarray(C['X'])
    X = np.asarray(X_full[keep][:, idx], dtype=float)
    y = np.asarray(C['y'], dtype=float)[keep]
    yt = np.asarray(transform.forward(y), dtype=float)
    g = np.asarray(C['groups'], dtype=object)[keep]
    if X.ndim != 2 or y.ndim != 1 or yt.shape != y.shape or (g.shape != y.shape) or (len(X) != len(y)):
        raise ValueError('Training arrays have incompatible shapes')
    if len(y) < 5 or not np.isfinite(X).all() or (not np.isfinite(y).all()) or (not np.isfinite(yt).all()):
        raise ValueError('Need at least 5 rows and finite features/targets; check feature preparation')
    if pd.isna(g).any() or np.var(y) == 0:
        raise ValueError('Groups must be present and target must vary')
    if len(set(g)) < 5:
        raise SystemExit(f'Need at least 5 scaffold groups; found {len(set(g))}')
    print(f'Rows={len(y)} | selected features={len(sel)} | scaffold groups={len(set(g))}')
    print('\n[1/3] Tuning LightGBM...')

    def objective_lgbm(t):
        max_depth = t.suggest_categorical('max_depth', [-1, 3, 4, 5, 6, 8, 10])
        max_leaves = 63 if max_depth <= 0 else min(63, 2 ** max_depth)
        params = dict(n_estimators=t.suggest_int('n_estimators', 300, 1600, step=100), learning_rate=t.suggest_float('learning_rate', 0.005, 0.1, log=True), num_leaves=t.suggest_int('num_leaves', 7, max_leaves), max_depth=max_depth, min_child_samples=t.suggest_int('min_child_samples', 5, 50), subsample=t.suggest_float('subsample', 0.6, 1.0), colsample_bytree=t.suggest_float('colsample_bytree', 0.5, 1.0), reg_alpha=t.suggest_float('reg_alpha', 1e-05, 10.0, log=True), reg_lambda=t.suggest_float('reg_lambda', 0.001, 30.0, log=True), min_split_gain=t.suggest_float('min_split_gain', 0.0, 1.0))
        res = _evaluate_model(X, y, yt, g, lambda: _make_lgbm(params), w_scaf, w_rand)
        t.set_user_attr('scaffold_r2', res['scaffold']['r2'])
        t.set_user_attr('random_r2', res['random']['r2'])
        t.set_user_attr('scaffold_rmse', res['scaffold']['rmse'])
        t.set_user_attr('random_rmse', res['random']['rmse'])
        return res['combined']
    lgb_study = _run_study('LightGBM', objective_lgbm, args.trials)
    lgb_params = dict(lgb_study.best_params)
    print(f"  Best LightGBM combined={lgb_study.best_value:.4f} | scaffold R²={lgb_study.best_trial.user_attrs['scaffold_r2']:.4f} | random R²={lgb_study.best_trial.user_attrs['random_r2']:.4f}")
    print('\n[2/3] Tuning RBF-SVR...')

    def objective_svr(t):
        params = dict(C=t.suggest_float('C', 0.01, 1000.0, log=True), epsilon=t.suggest_float('epsilon', 0.001, 1.0, log=True), gamma=t.suggest_float('gamma', 0.0001, 2.0, log=True))
        res = _evaluate_model(X, y, yt, g, lambda: _make_svr(params), w_scaf, w_rand)
        t.set_user_attr('scaffold_r2', res['scaffold']['r2'])
        t.set_user_attr('random_r2', res['random']['r2'])
        t.set_user_attr('scaffold_rmse', res['scaffold']['rmse'])
        t.set_user_attr('random_rmse', res['random']['rmse'])
        return res['combined']
    svr_study = _run_study('RBF-SVR', objective_svr, args.trials)
    svr_params = dict(svr_study.best_params)
    print(f"  Best RBF-SVR combined={svr_study.best_value:.4f} | scaffold R²={svr_study.best_trial.user_attrs['scaffold_r2']:.4f} | random R²={svr_study.best_trial.user_attrs['random_r2']:.4f}")
    print('\n[3/3] Tuning CatBoost...')

    def objective_cat(t):
        params = dict(iterations=t.suggest_int('iterations', 300, 1600, step=100), depth=t.suggest_int('depth', 4, 10), learning_rate=t.suggest_float('learning_rate', 0.005, 0.1, log=True), l2_leaf_reg=t.suggest_float('l2_leaf_reg', 0.1, 30.0, log=True), random_strength=t.suggest_float('random_strength', 0.001, 10.0, log=True), bagging_temperature=t.suggest_float('bagging_temperature', 0.0, 5.0), border_count=t.suggest_categorical('border_count', [32, 64, 128, 254]))
        res = _evaluate_model(X, y, yt, g, lambda: _make_catboost(params), w_scaf, w_rand)
        t.set_user_attr('scaffold_r2', res['scaffold']['r2'])
        t.set_user_attr('random_r2', res['random']['r2'])
        t.set_user_attr('scaffold_rmse', res['scaffold']['rmse'])
        t.set_user_attr('random_rmse', res['random']['rmse'])
        return res['combined']
    cat_study = _run_study('CatBoost', objective_cat, args.trials)
    cat_params = dict(cat_study.best_params)
    print(f"  Best CatBoost combined={cat_study.best_value:.4f} | scaffold R²={cat_study.best_trial.user_attrs['scaffold_r2']:.4f} | random R²={cat_study.best_trial.user_attrs['random_r2']:.4f}")
    print('\nRebuilding OOF predictions with the three tuned models...')
    lgb_best = _evaluate_model(X, y, yt, g, lambda: _make_lgbm(lgb_params), w_scaf, w_rand)
    svr_best = _evaluate_model(X, y, yt, g, lambda: _make_svr(svr_params), w_scaf, w_rand)
    cat_best = _evaluate_model(X, y, yt, g, lambda: _make_catboost(cat_params), w_scaf, w_rand)
    print('\nEvaluating fixed 0.21 RBF-SVR + 0.79 CatBoost ensemble...')
    svr_w = FINAL_SVR_WEIGHT
    cat_w = FINAL_CATBOOST_WEIGHT
    best_scaf_model = svr_w * svr_best['scaffold_pred_model'] + cat_w * cat_best['scaffold_pred_model']
    best_rand_model = svr_w * svr_best['random_pred_model'] + cat_w * cat_best['random_pred_model']
    ms = _metric_dict(y, best_scaf_model)
    mr = _metric_dict(y, best_rand_model)
    best_row = {'svr_w': svr_w, 'catboost_w': cat_w, 'scaffold_R2': ms['r2'], 'scaffold_RMSE': ms['rmse'], 'scaffold_MAE': ms['mae'], 'random_R2': mr['r2'], 'random_RMSE': mr['rmse'], 'random_MAE': mr['mae'], 'combined_score': w_scaf * ms['r2'] + w_rand * mr['r2']}
    scaf_point_ce = np.asarray(transform.inverse(best_scaf_model), dtype=float)
    rand_point_ce = np.asarray(transform.inverse(best_rand_model), dtype=float)
    scaf_lgb_ce = np.asarray(transform.inverse(lgb_best['scaffold_pred_model']), dtype=float)
    scaf_svr_ce = np.asarray(transform.inverse(svr_best['scaffold_pred_model']), dtype=float)
    scaf_cat_ce = np.asarray(transform.inverse(cat_best['scaffold_pred_model']), dtype=float)
    rand_lgb_ce = np.asarray(transform.inverse(lgb_best['random_pred_model']), dtype=float)
    rand_svr_ce = np.asarray(transform.inverse(svr_best['random_pred_model']), dtype=float)
    rand_cat_ce = np.asarray(transform.inverse(cat_best['random_pred_model']), dtype=float)
    scaf_unc = np.std(np.vstack([scaf_lgb_ce, scaf_svr_ce, scaf_cat_ce]), axis=0)
    rand_unc = np.std(np.vstack([rand_lgb_ce, rand_svr_ce, rand_cat_ce]), axis=0)
    scaf_unc_rho = _spearman(scaf_unc, np.abs(y - scaf_point_ce))
    rand_unc_rho = _spearman(rand_unc, np.abs(y - rand_point_ce))
    print(f'\nUncertainty utility: Spearman(3-model SD, |error|)')
    print(f'  Scaffold = {scaf_unc_rho:.4f}')
    print(f'  Random   = {rand_unc_rho:.4f}')
    paths.PRED_DIR.mkdir(parents=True, exist_ok=True)
    hp = {'architecture': '0.21 RBF-SVR + 0.79 CatBoost in transformed target space; LightGBM only contributes to disagreement', 'lgbm_params': lgb_params, 'svr_params': svr_params, 'catboost_params': cat_params, 'svr_w': svr_w, 'catboost_w': cat_w, 'feature_order': sel, 'target_transform': TARGET.target_transform, 'uncertainty_type': 'std_of_three_model_predictions_in_original_CE_space', 'evaluation_role': 'tuning_diagnostics_not_independent_test', 'scaffold_R2': best_row['scaffold_R2'], 'scaffold_RMSE': best_row['scaffold_RMSE'], 'scaffold_MAE': best_row['scaffold_MAE'], 'random_R2': best_row['random_R2'], 'random_RMSE': best_row['random_RMSE'], 'random_MAE': best_row['random_MAE'], 'scaffold_uncertainty_error_spearman': scaf_unc_rho, 'random_uncertainty_error_spearman': rand_unc_rho, 'scaffold_weight': w_scaf, 'random_weight': w_rand, 'cov': args.cov, 'trials_per_model': args.trials, 'individual_metrics': {'LightGBM': {'scaffold': lgb_best['scaffold'], 'random': lgb_best['random']}, 'RBF-SVR': {'scaffold': svr_best['scaffold'], 'random': svr_best['random']}, 'CatBoost': {'scaffold': cat_best['scaffold'], 'random': cat_best['random']}}}
    import os
    import tempfile
    fd, tmp_name = tempfile.mkstemp(prefix='hparams_', suffix='.pkl', dir=paths.HPARAMS.parent)
    os.close(fd)
    try:
        joblib.dump(hp, tmp_name)
        os.replace(tmp_name, paths.HPARAMS)
    finally:
        if os.path.exists(tmp_name):
            os.remove(tmp_name)
    pd.DataFrame([best_row]).to_csv(paths.PRED_DIR / 'fixed_ensemble_metrics.csv', index=False)
    pd.DataFrame({'experimental_CE': y, 'scaffold_group': g, 'scaffold_pred': scaf_point_ce, 'scaffold_disagreement': scaf_unc, 'random_pred': rand_point_ce, 'random_disagreement': rand_unc, 'scaffold_svr': scaf_svr_ce, 'scaffold_catboost': scaf_cat_ce, 'scaffold_lightgbm': scaf_lgb_ce, 'random_svr': rand_svr_ce, 'random_catboost': rand_cat_ce, 'random_lightgbm': rand_lgb_ce}).to_csv(paths.PRED_DIR / 'fixed_ensemble_oof.csv', index=False)
    _save_trials(lgb_study, 'optuna_lightgbm_trials.csv')
    _save_trials(svr_study, 'optuna_svr_trials.csv')
    _save_trials(cat_study, 'optuna_catboost_trials.csv')
    _plot_histories({'LightGBM': lgb_study, 'RBF-SVR': svr_study, 'CatBoost': cat_study})
    print('\n' + '=' * 88)
    print('TUNING COMPLETE')
    print('=' * 88)
    print(f'Saved hyperparameters -> {paths.HPARAMS}')
    print(f'Point predictor       -> {svr_w:.2f} RBF-SVR + {cat_w:.2f} CatBoost')
    print('Uncertainty models    -> LightGBM, RBF-SVR, CatBoost')
    print(f"Scaffold R²           -> {best_row['scaffold_R2']:.4f}")
    print(f"Scaffold RMSE         -> {best_row['scaffold_RMSE']:.4f}")
    print(f"Scaffold MAE          -> {best_row['scaffold_MAE']:.4f}")
    print(f'Uncertainty/error rho -> {scaf_unc_rho:.4f}')
    print('\nNext:')
    print('  python -m batterygen.predictive.train')
if __name__ == '__main__':
    main()

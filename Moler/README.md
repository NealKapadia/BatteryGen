# MoLeR workflow

This folder holds the first discovery workflow from the paper (Results, "MoLeR-based molecular
generation and additive screening"; Figures 1-2). It couples the pretrained **MoLeR** graph
generator with an **XGBoost** Coulombic efficiency (CE) predictor and a set of chemistry filters.
Its shortlist gave the two additives DAP and DPP, which raised CE to 97.08 % and 98.44 %
(baseline 95.56 %). The limits of this workflow motivated BatteryGen AI (see `../BatteryGen/`).

```mermaid
flowchart LR
    A["s1.csv - AHTech CE data"] --> B["1_feature_engineering.py - RDKit + Mordred + xTB"]
    B --> C["2_train_models.py - 5 models, Optuna, pick XGBoost"]
    C --> D["3_recursive_with_filters.py - MoLeR generate, filter, predict, re-seed"]
    M["MoLeR checkpoint"] --> D
    D --> E["top_20_generated_molecules.xlsx"]
```

## Files

| Path | What it is |
|---|---|
| `Moler pipeline workflow.ipynb` | Notebook that checks the environment and runs steps 1-3 in order. |
| `Generative model/GNN_Edge_MLP_MoLeR_best.pkl` | Pretrained MoLeR checkpoint (trained on about 1.27 M GuacaMol molecules). |
| `Predictive model/1_feature_engineering.py` | **Step 1.** Computes RDKit, Mordred (2D) and GFN2-xTB descriptors for every row of `s1.csv`. |
| `Predictive model/2_train_models.py` | **Step 2.** Tunes XGBoost, LightGBM, HistGradientBoosting, ExtraTrees and RandomForest with Optuna (40 trials, 5-fold CV), scores them on a fixed 20 % hold-out, and refits the winner on all data. |
| `Predictive model/s1.csv` | AHTech CE dataset: 572 measurements, additive SMILES, LogMolarRatio, three replicate CEs and their mean. |
| `Predictive model/cleaned_final_features.csv` | Output of step 1: the dataset plus 1,618 descriptors (input to steps 2 and 3). |
| `Predictive model/cleaned_final_features_partial.csv` | Checkpoint file that step 1 writes while it runs (lets a stopped run resume). |
| `Predictive model/feature_engineering_failures.csv` | Molecules for which xTB failed in step 1 (mostly salts). |
| `Predictive model/model/` | Output of step 2 (see below). |
| `Workflow/3_recursive_with_filters.py` | **Step 3.** Recursive MoLeR generation with hard and soft filters, XGBoost CE prediction and re-seeding. |

Contents of `Predictive model/model/` (step 2 writes these to a folder called `saved_models/`):

| File | What it is |
|---|---|
| `xgb_best_model.joblib` | Tuned XGBoost pipeline, refit on all 572 rows. **Used by step 3.** |
| `preprocessor.joblib` | Imputer + variance filter fitted on the training features. **Used by step 3.** |
| `final_best_model.joblib`, `final_xgboost_model.joblib` | The same final model saved under its generic and model-specific names. |
| `best_model_80pct_holdout_evaluated.joblib` | The model trained on 80 % of the data that gave the reported hold-out scores. |
| `model_feature_columns.joblib` | The ordered list of input feature columns. |
| `final_model_info.json` | Selected model, hold-out R2 (0.758), and the best hyperparameters. |
| `Files.png` | Screenshot of the console summary at the end of step 2. |

## Step-by-step

### Step 1 - Install xTB

Install xTB 6.7 ([guide](https://xtb-docs.readthedocs.io/en/latest/setup.html)) and make sure
`xtb --version` works in a new terminal. On Windows, download the release zip and add its
`bin` folder to your PATH. With conda on Linux or macOS: `conda install -c conda-forge xtb`.

### Step 2 - Create the Python environment

MoLeR needs TensorFlow 2.9, which needs an older Python. The paper used Python 3.9.16.

```bash
conda create -n moler-env python=3.9 -y
conda activate moler-env
pip install molecule-generation tensorflow==2.9.1 protobuf==3.19.6
pip install rdkit mordredcommunity "numpy<2" pandas scikit-learn xgboost lightgbm optuna matplotlib openpyxl joblib
```

Versions used for the paper: TensorFlow 2.9.1, RDKit 2022.09.1, NumPy 1.24.3,
scikit-learn 1.6.1, XGBoost 2.1.4, Mordred 2.0.7, Optuna 4.9.0, pandas 2.3.3.
The saved `.joblib` models load most reliably with the same scikit-learn and XGBoost versions.

Check the install:

```bash
python -c "import molecule_generation, tensorflow, rdkit, mordred, xgboost; print('ok')"
```

### Step 3 - Set up one working folder

The three scripts read and write files in the **current folder**, so copy everything into one
working folder first (this leaves the repository unchanged). From the repository root:

**Windows (PowerShell)**

```powershell
$W = "moler_run"
New-Item -ItemType Directory -Force $W, "$W\MODEL_DIR", "$W\saved_models" | Out-Null
Copy-Item "Moler\Predictive model\*.py", "Moler\Predictive model\*.csv" $W
Copy-Item "Moler\Workflow\3_recursive_with_filters.py", "Moler\Moler pipeline workflow.ipynb" $W
Copy-Item "Moler\Generative model\GNN_Edge_MLP_MoLeR_best.pkl" "$W\MODEL_DIR\"
Copy-Item "Moler\Predictive model\model\*" "$W\saved_models\"
cd $W
```

**macOS / Linux**

```bash
W=moler_run
mkdir -p "$W/MODEL_DIR" "$W/saved_models"
cp "Moler/Predictive model/"*.py "Moler/Predictive model/"*.csv "$W/"
cp "Moler/Workflow/3_recursive_with_filters.py" "Moler/Moler pipeline workflow.ipynb" "$W/"
cp "Moler/Generative model/GNN_Edge_MLP_MoLeR_best.pkl" "$W/MODEL_DIR/"
cp "Moler/Predictive model/model/"* "$W/saved_models/"
cd "$W"
```

The working folder now looks like this:

```
moler_run/
  1_feature_engineering.py
  2_train_models.py
  3_recursive_with_filters.py
  s1.csv
  cleaned_final_features.csv
  MODEL_DIR/GNN_Edge_MLP_MoLeR_best.pkl
  saved_models/xgb_best_model.joblib, preprocessor.joblib, ...
```

### Step 4 - (Optional) Recompute the features

Skip this step to use the included `cleaned_final_features.csv`.

```bash
python 1_feature_engineering.py
```

It processes the 572 rows one at a time (RDKit + Mordred + one xTB run per molecule) and
saves progress to `cleaned_final_features_partial.csv` as it goes. Expect several hours on a
laptop. Output: `cleaned_final_features.csv`, `feature_engineering_failures.csv`.

### Step 5 - (Optional) Retrain the CE predictor

Skip this step to use the included trained model in `saved_models/`.

```bash
python 2_train_models.py
```

Set `QUICK_RUN = True` near the top of the script for a fast test (5 trials, 3 folds). The full
run (40 trials per model, 5 models) can take several hours. Outputs:

- `saved_models/` - the models listed in the table above
- `visualizations/` - predicted-vs-actual plot and Optuna history
- `predictive ML performance metrics/` - per-model trial logs and `train_test_model_comparison.csv`

### Step 6 - Generate and screen candidates

```bash
python 3_recursive_with_filters.py
```

What it does each iteration (defaults at the top of the script):

1. Samples `BATCH_SIZE = 1000` molecules from MoLeR, starting from the latent space and then
   from seeds around the best molecules so far.
2. Rejects clearly unusable structures with `HARD_FILTERS` (elements, charge -1 to +1,
   MW 30-350, 2-40 heavy atoms, one fragment, closed shell).
3. Scores physicochemical preferences with graded `SOFT_FILTERS` (0-1 per property, not a
   hard cut-off).
4. Computes Mordred + xTB descriptors for up to `MAX_EXPENSIVE_EVALUATIONS = 400` molecules and
   predicts their CE with the XGBoost model.
5. Keeps the `TOP_K = 50` best and uses them as seeds for the next iteration.

After `ITERATIONS = 10`, the 20 best unique molecules are printed and saved to
**`top_20_generated_molecules.xlsx`**. xTB temporary files are deleted automatically.

### Or: run everything from the notebook

Copy `Moler pipeline workflow.ipynb` into the working folder (Step 3 does this), start Jupyter
there with the `moler-env` environment, and run the cells in order. Cell 4 prints the MoLeR
checkpoint folder; change its `MODEL_DIR` path to your `MODEL_DIR` folder.

## Troubleshooting

- **`xTB executable not found` / xTB is `None`**: xTB is not on the PATH of the Python that
  runs the script. Restart the terminal or Jupyter after installing xTB.
- **MoLeR fails to load the model**: `MODEL_DIR/` must contain only the one `.pkl` checkpoint,
  and TensorFlow must be 2.9.x with protobuf 3.19.x.
- **`FileNotFoundError: saved_models/xgb_best_model.joblib`**: run step 3 from the working
  folder, not from `Moler/Workflow/`.
- **Warnings like `UFFTYPER: Unrecognized charge state`** come from RDKit force-field set-up for
  charged molecules and are harmless.

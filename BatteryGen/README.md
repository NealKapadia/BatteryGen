# BatteryGen AI workflow

This folder holds the main workflow from the paper (Results, "BatteryGen AI predictive framework"
onward; Figures 3-5). It pairs **BatteryGen**, a conditional SELFIES variational autoencoder
trained on 7,116,053 molecules, with **BatteryPred**, an ensemble Coulombic efficiency (CE)
predictor, and ranks generated candidates by predicted CE minus a model-disagreement penalty.

Four additives from its shortlist were tested at 1 mol% in Zn||Cu cells. The best,
**2-(pyridin-2-yl)ethanamine (AEP)**, reached a mean CE of 98.87 ± 0.09 % over the first 200
cycles (baseline 95.56 ± 0.49 %), against a predicted 98.02 %.

```mermaid
flowchart TB
    CSV["s1.csv - 572 CE measurements"] --> FEAT["features.py - 19 RDKit + 7 xTB + LogMolarRatio"]
    FEAT --> SEL["select.py - RFE-CV, scaffold folds -> 11 features"]
    SEL --> TUNE["tune.py - Optuna on SVR, CatBoost, LightGBM"]
    TUNE --> TRAIN["train.py - BatteryPred = 0.21 SVR + 0.79 CatBoost"]
    GEN["BatteryGen SELFIES-VAE - best.pt"] --> LOOP["design.py - generate, filter, screen, re-seed"]
    TRAIN --> LOOP
    LOOP --> XTB["xTB refinement of the top 60"]
    XTB --> RANK["Rank by CE - 0.5 x disagreement"]
    RANK --> OUT["candidates.csv"]
```

**Model summary**

| Part | What it is |
|---|---|
| Generator | Conditional SELFIES-VAE: 2-layer bidirectional GRU encoder (1,024 units per direction), 256-dimensional latent space, decoder conditioned on the latent vector and 11 normalized descriptors. Trained on 7.12 M molecules from Molport, ChEMBL-37, ZINC, OEDB and CALiSol-23. |
| Target | `z = -log10(1 - CE/100)`, clipped to `1e-3`, which spreads out differences near 100 % CE. |
| Features | 19 RDKit descriptors + 7 GFN2-xTB electronic descriptors + LogMolarRatio = 27 candidates, reduced to 11 by RFE with scaffold-grouped CV (ExtraTrees). |
| BatteryPred | Point prediction `0.21 x RBF-SVR + 0.79 x CatBoost` in transformed space; disagreement = spread of RBF-SVR, CatBoost and LightGBM in CE units. Scaffold-CV RMSE 6.028, MAE 3.244, R2 0.434. |
| Ranking | `S = predicted CE - 0.5 x disagreement`, after xTB refinement of the top 60. |

Pretrained generator weights: [huggingface.co/SuLabUTD/BatteryGen](https://huggingface.co/SuLabUTD/BatteryGen)

---

## Files

The folders group the code by role. Section 2 below turns them into the runnable `batterygen`
package, where each file becomes the module named in its header comment.

| Path | What it is |
|---|---|
| `BatteryGenAI workflow.ipynb` | Notebook that runs the whole workflow, as used for the paper. |
| **`Generative model codes/Generative model codes/`** | The BatteryGen generator. |
| &nbsp;&nbsp;`config.py` | All paths, model sizes and training settings (`BATTERYGEN_*` environment overrides). |
| &nbsp;&nbsp;`data.py`, `model.py`, `infer.py` | SELFIES/RDKit data layer, the VAE itself, and inference helpers. |
| &nbsp;&nbsp;`api.py` | The `BatteryGen` class: generate, encode, decode, score. |
| &nbsp;&nbsp;`train.py`, `add_data.py`, `make_split.py` | Train the generator from scratch, add training data, build the scaffold split. |
| &nbsp;&nbsp;`generate.py`, `search.py`, `evaluate.py`, `report.py` | Generate from the command line, latent/catalog search, benchmarks, HTML report. |
| &nbsp;&nbsp;`finetune.py` | Fine-tune the generator on your own SMILES. |
| &nbsp;&nbsp;`membership.py`, `llm.py` | Molport catalog lookup; optional language-model helper. |
| &nbsp;&nbsp;`qm9.py`, `finetune_dft.py`, `hf_data.py`, `openqdc_data.py`, `pipeline.py` | Optional extras (DFT grounding, extra corpora). Not used for the paper results. |
| **`Generative model codes/Output checkpoints/`** | `vocab.json`, `descriptor_stats.json`, `meta.json` - the small generator files. `best.pt` (480 MB) is on Hugging Face. |
| **`Predictive model codes/Predictive model codes/`** | BatteryPred. |
| &nbsp;&nbsp;`target.py` | The one configuration block: dataset columns, transform, chemistry framing. Presets for Zn, Li, Na, K. |
| &nbsp;&nbsp;`features.py`, `select.py`, `tune.py`, `train.py` | Pipeline steps 1-4. |
| &nbsp;&nbsp;`transform.py`, `paths.py`, `xtb_label.py` | CE transform (Equation 1), artifact locations, the xTB runner. |
| **`Predictive model codes/Output checkpoints/`** | The trained BatteryPred: `production_model.pkl`, `best_hparams.pkl`, `selected_features.json`, `feature_cache.pkl`, `xtb_cache.csv`. |
| **`Predictive model codes/Select 3 predictive models/`** | The model-selection study (Figure 4A): `screen_seven_models.py`, `reproduce_blend_weights.py`, their notebook, and the resulting CSVs (`screen_01_single.csv` ... `screen_04_third.csv`, `blend_weight_scan.csv`). |
| **`Workflow/`** | The inverse-design loop: `design.py`, `sampling.py`, `design_llm.py`, `rag.py`, and the launcher `run_design.py`. |
| **`Supporting  files/`** | `pyproject.toml`, `requirements.txt`, `.env.example`, `.gitignore`, the package `__init__.py`, and `download_generator.py`. |
| **`tests/`** | `pytest` suite for the assembled package. |

---

## Running it

### 1. What you need

- **Python 3.10 or newer** (the paper used 3.11).
- **xTB 6.7** on your PATH: [install guide](https://xtb-docs.readthedocs.io/en/latest/setup.html).
  Check with `xtb --version`. Without it you can still run everything with `--no-xtb`, but the
  electronic descriptors (and the paper's numbers) need it.
- About **1 GB** of free disk space for the generator weights.
- A GPU is optional. Everything below runs on a CPU; a GPU is only needed to retrain the
  generator from scratch.

```bash
conda create -n batterygen python=3.11 -y
conda activate batterygen
```

### 2. Assemble the runnable package

The folders in this repository are grouped for reading. The code imports itself as
`batterygen.core`, `batterygen.predictive` and so on, so copy the files into that layout once.
Save the script below as `assemble.py` **in the repository root** (next to `Moler/` and
`BatteryGen/`) and run `python assemble.py`. It only copies; nothing in the repository changes.

```python
from pathlib import Path
import shutil

src = Path("BatteryGen")          # the BatteryGen folder from this repository
dst = Path("batterygen")          # the runnable package that will be created
gen = src / "Generative model codes" / "Generative model codes"
pred = src / "Predictive model codes" / "Predictive model codes"
wf = src / "Workflow"
sup = src / "Supporting  files"

layout = {
    "core":       [(gen, ["config.py", "data.py", "model.py", "infer.py", "api.py",
                          "finetune.py", "membership.py", "llm.py"])],
    "generative": [(gen, ["train.py", "add_data.py", "make_split.py", "generate.py",
                          "search.py", "evaluate.py", "report.py", "pipeline.py"])],
    "grounding":  [(gen, ["qm9.py", "finetune_dft.py", "hf_data.py", "openqdc_data.py"]),
                   (pred, ["xtb_label.py"])],
    "predictive": [(pred, ["target.py", "paths.py", "transform.py", "features.py",
                           "select.py", "tune.py", "train.py", "__init__.py"]),
                   (wf, ["design.py", "design_llm.py", "rag.py", "sampling.py"])],
    "electrolyte": [],
    "tests":      [(src / "tests", ["conftest.py", "test_core.py", "test_naming.py"])],
}
for sub, groups in layout.items():
    (dst / sub).mkdir(parents=True, exist_ok=True)
    for folder, names in groups:
        for name in names:
            shutil.copy2(folder / name, dst / sub / name)
    init = dst / sub / "__init__.py"
    if not init.exists() and sub != "tests":
        init.write_text('"""BatteryGen subpackage."""\n', encoding="utf-8")

for name in ["__init__.py", "pyproject.toml", "requirements.txt", ".env.example",
             "download_generator.py", "README.md"]:
    shutil.copy2(sup / name, dst / name)
shutil.copy2(wf / "run_design.py", dst / "run_design.py")
if Path("LICENSE").exists():
    shutil.copy2("LICENSE", dst / "LICENSE")

# The AHTech dataset, where the pipeline looks for it by default.
s1 = Path("Moler") / "Predictive model" / "s1.csv"
if s1.exists():
    (dst / "data").mkdir(exist_ok=True)
    shutil.copy2(s1, dst / "data" / "s1.csv")

# The trained BatteryPred shipped with the paper (lets you skip steps 4-5 below).
art = dst / "batterygen_artifacts"
(art / "predictive").mkdir(parents=True, exist_ok=True)
for f in (src / "Predictive model codes" / "Output checkpoints").iterdir():
    shutil.copy2(f, art / "predictive" / f.name)
(art / "processed").mkdir(parents=True, exist_ok=True)
for name in ["vocab.json", "descriptor_stats.json", "meta.json"]:
    shutil.copy2(src / "Generative model codes" / "Output checkpoints" / name,
                 art / "processed" / name)
print("Created", dst.resolve())
```

You now have:

```
batterygen/
  core/  generative/  predictive/  grounding/  electrolyte/  tests/
  run_design.py  download_generator.py  pyproject.toml  requirements.txt  .env.example
  data/s1.csv
  batterygen_artifacts/
    predictive/production_model.pkl, best_hparams.pkl, selected_features.json, feature_cache.pkl, xtb_cache.csv
    processed/vocab.json, descriptor_stats.json, meta.json
```

### 3. Install

```bash
cd batterygen
pip install ".[full]"
pip install lightgbm catboost      # BatteryPred's two gradient-boosting models
```

For an NVIDIA GPU, install the CUDA build of PyTorch **first**:
`pip install torch --index-url https://download.pytorch.org/whl/cu124`.

Versions used for the paper: NumPy 2.4.6, pandas 3.0.5, scikit-learn 1.9.0, LightGBM 4.7.0,
CatBoost 1.2.10, Optuna 4.9.0. Loading the included `production_model.pkl` is most reliable
with the same scikit-learn version.

Check the install:

```bash
python -c "import batterygen; print(batterygen.__version__)"
python -m pytest -q tests          # optional
```

Installing also creates short commands (`batterygen`, `batterygen-pred-train`,
`batterygen-pred-design`, ...) that do the same as the `python -m batterygen.<module>` forms
used below. Two of them, `batterygen-preprocess` and `batterygen-electrolyte`, point at
optional modules that are not part of this release and will report a missing module; nothing
in the workflow below uses them, and a few tests in `tests/` fail for the same reason.

### 4. Get the generator weights

`best.pt` (about 480 MB) is hosted on Hugging Face, not in this repository.

```bash
python download_generator.py
```

This writes `batterygen_artifacts/checkpoints/best.pt` plus the vocabulary files. If the
repository is gated, run `huggingface-cli login` first and request access on the
[model page](https://huggingface.co/SuLabUTD/BatteryGen).

All later commands read and write inside `batterygen_artifacts/`. If you move that folder,
point `BATTERYGEN_ART_DIR` at it:

```bash
export BATTERYGEN_ART_DIR="$PWD/batterygen_artifacts"          # Windows PowerShell:
                                                               # $env:BATTERYGEN_ART_DIR = "$PWD\batterygen_artifacts"
```

### 5. Build BatteryPred (optional - a trained model is included)

Run these four steps to rebuild the predictor from the CE dataset. Skip to Step 6 to use the
`production_model.pkl` that came with the repository.

```bash
# 1. Features: 19 RDKit + 7 GFN2-xTB descriptors + LogMolarRatio for all 572 rows.
#    xTB runs once per unique molecule and is cached in predictive/xtb_cache.csv.
python -m batterygen.predictive.features --csv data/s1.csv       # add --no-xtb to skip xTB

# 2. Feature selection: RFE with scaffold-grouped CV (ExtraTrees); LogMolarRatio is pinned.
python -m batterygen.predictive.select                           # -> selected_features.json (11 features)

# 3. Tuning: Optuna (multivariate TPE) for RBF-SVR, CatBoost and LightGBM, maximizing
#    J = 0.70 x scaffold R2 + 0.30 x random R2. Takes a few hours on a CPU.
python -m batterygen.predictive.tune                             # -> best_hparams.pkl

# 4. Final fit: 0.21 RBF-SVR + 0.79 CatBoost, with LightGBM kept for disagreement.
python -m batterygen.predictive.train                            # -> production_model.pkl
```

Step 4 prints the scaffold-split and random-split R2 for the ensemble.

Changing chemistry: everything about the problem (column names, replicate columns, target
transform, cation, objective) lives in `predictive/target.py`, which also ships presets for
Li, Na, K and Zn (`export BATTERYGEN_TARGET=Li`). Edit that file, not the pipeline.

### 6. Predict CE for specific molecules

This reproduces the predicted values in Figure 5F for the four tested additives
(AEP, DEGEE, EGEE, EPP):

```python
from batterygen.predictive import train
import pandas as pd

smiles = ["NCCc1ccccn1", "CCOCCOCCO", "CCOCCO", "CCOCCCO"]   # AEP, DEGEE, EGEE, EPP
model = train.load_production()
result = train.predict(model, smiles, compute_xtb=True)       # needs xTB on PATH

print(pd.DataFrame([
    {"SMILES": s,
     "Predicted_CE": result[s]["pred"],
     "Disagreement_SD": result[s]["unc"],
     "Domain_Sim": result[s]["domain_sim"]}
    for s in smiles
]).sort_values("Predicted_CE", ascending=False))
```

`pred` is the ensemble CE, `unc` the three-model disagreement, and `domain_sim` the highest
Tanimoto similarity (2,048-bit Morgan, radius 2) to any training molecule. With
`compute_xtb=False` the electronic descriptors are filled with training medians, which changes
the numbers.

### 7. Run the inverse-design loop

```bash
python run_design.py --n 1200 --rounds 3 --shortlist 60 --top 30 --out candidates.csv
```

A quick test first: `python run_design.py --n 100 --rounds 1 --shortlist 20 --top 10 --out candidates_test.csv`.

Each round samples `--n` molecules (the first round from the prior, later rounds around the
best candidates so far, with the conditioning vector set to zero as in the paper), filters the
chemistry, screens them with BatteryPred, then runs real xTB on the `--shortlist` best and
ranks them by `predicted CE - 0.5 x disagreement`. The output CSV lands in
`batterygen_artifacts/design/` and holds the ranked candidates with their predictions,
descriptors, disagreement and similarity to the training set.

`run_design.py` is a wrapper that keeps artifacts in one place and fetches missing generator
files; `python -m batterygen.predictive.design --help` shows every option of the loop itself,
including `--lam` (the disagreement weight), `--min-target`, and `--context "LogMolarRatio=-1.5"`.

Optional language-model triage and literature grounding (`--llm`, `--rag`) need API keys: copy
`.env.example` to `.env` and fill in the Azure endpoints. Without keys the loop runs exactly as
it did for the paper; these features were not used to pick the tested additives.

### 8. Reproduce the model-selection study (Figure 4A)

`Predictive model codes/Select 3 predictive models/` is standalone: it only needs
`feature_cache.pkl` and `production_model.pkl`, both already in that folder.

```bash
cd "BatteryGen/Predictive model codes/Select 3 predictive models"
pip install numpy pandas scipy scikit-learn joblib rdkit catboost lightgbm "xgboost==3.2.0"
python screen_seven_models.py --dir . --out .        # -> screen_01..04 CSVs
python reproduce_blend_weights.py --dir . --out .    # -> blend_weight_scan.csv
```

`screen_seven_models.py` scores seven regressors with scaffold CV, scans blend weights for all
21 pairs, and picks the point-prediction pair plus the third model used for disagreement.
`reproduce_blend_weights.py` reproduces the 0.79 CatBoost / 0.21 RBF-SVR split.

### Or: run everything from the notebook

`BatteryGenAI workflow.ipynb` is the notebook used for the paper. Run it from inside the
assembled `batterygen` package folder with that environment's Jupyter kernel. The early cells
check the environment and xTB; the paths near the top (`%cd ...`, the `best.pt` path) are from
the authors' machine, so change them to yours before running.

## Retraining the generator from scratch (not needed to reproduce the paper)

A GPU is strongly recommended; the published model trained for six epochs on 7.12 M molecules.

```bash
export BATTERYGEN_ART_DIR="$PWD/my_model"
python -m batterygen.generative.add_data --input mydata.smi --tag mydata --recompute-stats
python -m batterygen.generative.make_split
python -m batterygen.generative.train --epochs 6 --batch 320     # --resume to continue
python -m batterygen.generative.evaluate
```

To adapt the published generator to your own molecules instead:
`python -m batterygen.core.finetune --input my_molecules.smi --epochs 3`.

## Troubleshooting

- **`No module named batterygen`** - run from the assembled package folder, or `pip install .`
  so it is importable anywhere.
- **`weights not found`** - run `python download_generator.py`, or set `BATTERYGEN_ART_DIR` to
  the folder that holds `checkpoints/best.pt`.
- **A step cannot write its output** - `BATTERYGEN_ART_DIR` is pointing at the read-only Hugging
  Face cache. Point it at a writable copy.
- **`InconsistentVersionWarning` when loading `production_model.pkl`** - your scikit-learn
  differs from the one that saved it (1.9.0). Usually harmless; install 1.9.0 to be exact.
- **xTB errors or all xTB features missing** - confirm `xtb --version` works in the same shell,
  or set `XTB_EXE` to its full path. `--no-xtb` skips those features.
- **Out of memory while training the generator** - lower `--batch`.
- **`--llm` or `--rag` do nothing** - they need API keys in `.env`.

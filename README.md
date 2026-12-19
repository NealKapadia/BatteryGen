# BatteryGen AI: generative discovery of electrolyte additives for aqueous zinc batteries

This repository holds the code, trained models and data for the paper

> **Generative machine learning enables discovery of high-efficiency electrolyte additives for aqueous zinc batteries**
> Supraja Rabichandra Garnaik, Neal Kapadia, Jiaqi Ke, Duyen Le Tran, Ziyou Song, and Laisuo Su
> (The University of Texas at Dallas; University of Michigan)

The paper builds two molecular discovery workflows that couple a molecule **generator** with a
**Coulombic efficiency (CE) predictor** trained on the AHTech experimental dataset (572
measurements, 180 additives in 0.5 M ZnSO4):

| Folder | Workflow | Generator | CE predictor | Additives tested |
|---|---|---|---|---|
| [`Moler/`](Moler/README.md) | The first, MoLeR-based workflow (paper Figures 1-2) | MoLeR (graph VAE, pretrained on GuacaMol) | XGBoost on 1,618 RDKit + Mordred + xTB descriptors | DAP, DPP |
| [`BatteryGen/`](BatteryGen/README.md) | **BatteryGen AI**, the main workflow (paper Figures 3-5) | BatteryGen (conditional SELFIES-VAE, 7.1 M molecules) | **BatteryPred**: 0.21 RBF-SVR + 0.79 CatBoost on 11 features, with LightGBM for model disagreement | AEP, EGEE, DEGEE, EPP |

The best additive found, **2-(pyridin-2-yl)ethanamine (AEP)**, reached a mean CE of
**98.87 ± 0.09 %** over the first 200 cycles in Zn||Cu cells at 1 mol%, against
95.56 ± 0.49 % for the additive-free electrolyte. BatteryPred predicted 98.02 % for it.

Pretrained BatteryGen generator weights and the model card:
[huggingface.co/SuLabUTD/BatteryGen](https://huggingface.co/SuLabUTD/BatteryGen)

```mermaid
flowchart LR
    DATA["AHTech CE dataset - s1.csv"] --> PM["CE predictor"]
    GEN["Generator - MoLeR or BatteryGen"] --> LOOP["Generate, filter, predict CE, re-seed"]
    PM --> LOOP
    LOOP --> RANK["Ranked candidates"]
    RANK --> EXP["Zn||Cu cell testing"]
```

---

## Contents

1. [Repository layout](#1-repository-layout)
2. [What you need](#2-what-you-need)
3. [Quick start](#3-quick-start)
4. [Running the MoLeR workflow](#4-running-the-moler-workflow)
5. [Running the BatteryGen AI workflow](#5-running-the-batterygen-ai-workflow)
6. [Paper results and where they come from](#6-paper-results-and-where-they-come-from)
7. [Data](#7-data)
8. [License and citation](#8-license-and-citation)

---

## 1. Repository layout

```
.
├── README.md                         this file
├── LICENSE
├── Moler/                            first workflow (MoLeR + XGBoost)
│   ├── README.md                     step-by-step guide for this folder
│   ├── Moler pipeline workflow.ipynb notebook that runs steps 1-3
│   ├── Generative model/             pretrained MoLeR checkpoint (GNN_Edge_MLP_MoLeR_best.pkl)
│   ├── Predictive model/             step 1 (features) and step 2 (training) + data + saved models
│   └── Workflow/                     step 3: recursive generation and screening
└── BatteryGen/                       main workflow (BatteryGen + BatteryPred)
    ├── README.md                     step-by-step guide for this folder
    ├── BatteryGenAI workflow.ipynb   notebook that runs the full workflow
    ├── Generative model codes/       BatteryGen SELFIES-VAE code + small generator files
    ├── Predictive model codes/       BatteryPred code, trained model, and the model-screening study
    ├── Workflow/                     inverse-design loop (generate -> predict -> rank)
    ├── Supporting  files/            package files (pyproject, requirements, .env.example, ...)
    └── tests/                        automated tests
```

Every code file starts with a short header comment saying what it does and how to run it.

## 2. What you need

- **Python.** The two workflows need different environments, so make two:
  - MoLeR workflow: Python 3.9 with TensorFlow 2.9 (MoLeR's requirement).
  - BatteryGen AI workflow: Python 3.10 or newer (the paper used 3.11).
- **xTB 6.7** (GFN2-xTB) on your PATH, for the electronic descriptors.
  Install guide: [xtb-docs.readthedocs.io](https://xtb-docs.readthedocs.io/). Check with `xtb --version`.
- **(Optional) An NVIDIA GPU.** Everything in the paper's screening runs on a CPU; a GPU only
  speeds up generation and is needed to retrain the BatteryGen generator from scratch.
- **(Optional) Conda** ([Miniconda](https://docs.conda.io/en/latest/miniconda.html)) makes the
  RDKit, xTB and TensorFlow installs easier.

## 3. Quick start

```bash
git clone https://github.com/NealKapadia/BatteryGen.git
cd BatteryGen
```

Then follow the guide for the workflow you want:

- **BatteryGen AI** (main paper results): [`BatteryGen/README.md`](BatteryGen/README.md)
- **MoLeR** (first workflow): [`Moler/README.md`](Moler/README.md)

The fastest check that things work is to predict CE for the four tested additives with the
trained BatteryPred model (BatteryGen guide, Steps 1-3 and Step 6). It needs no GPU and no
model weights download.

## 4. Running the MoLeR workflow

Summary (full details in [`Moler/README.md`](Moler/README.md)):

1. Create a Python 3.9 environment and install `molecule-generation`, `tensorflow==2.9.1`,
   `rdkit`, `mordredcommunity`, `xgboost`, `lightgbm`, `optuna`, `scikit-learn`, `pandas`,
   `matplotlib`, `openpyxl`.
2. Put the three scripts, `s1.csv`, the `MODEL_DIR/` folder (with the MoLeR checkpoint) and
   `saved_models/` (the trained XGBoost files) in one working folder.
3. Run `1_feature_engineering.py` -> `2_train_models.py` -> `3_recursive_with_filters.py`
   (or run `Moler pipeline workflow.ipynb`). Steps 1-2 are optional because the features and
   trained model are already included.
4. The top 20 candidates are written to `top_20_generated_molecules.xlsx`.

## 5. Running the BatteryGen AI workflow

Summary (full details in [`BatteryGen/README.md`](BatteryGen/README.md)):

1. Create a Python 3.11 environment.
2. Assemble the runnable `batterygen` package from the folders with the short script in the
   BatteryGen guide (it copies files; nothing in the repository is changed).
3. `pip install ".[full]" lightgbm catboost` inside the assembled package.
4. Download the generator weights (`best.pt`) from Hugging Face.
5. Rebuild BatteryPred (`features` -> `select` -> `tune` -> `train`) or use the trained model
   that is included.
6. Run the inverse-design loop:
   `python run_design.py --n 1200 --rounds 3 --shortlist 60 --top 30 --out candidates.csv`

## 6. Paper results and where they come from

| Paper item | Produced by |
|---|---|
| Fig. 1A, Figs. S1-S3 (XGBoost selection, test R2 = 0.75) | `Moler/Predictive model/2_train_models.py` |
| Fig. 1B, Fig. 2A, Table S1 (MoLeR shortlist) | `Moler/Workflow/3_recursive_with_filters.py` |
| Fig. 3A (27 candidate features -> 11 selected) | `BatteryGen/Predictive model codes/Predictive model codes/features.py`, `select.py` |
| Fig. 4A and the residual-correlation analysis (seven-model screen, 21 pairs) | `BatteryGen/Predictive model codes/Select 3 predictive models/screen_seven_models.py` |
| 0.21 RBF-SVR / 0.79 CatBoost blend | `.../Select 3 predictive models/reproduce_blend_weights.py` |
| Fig. 4C-E (BatteryPred scaffold-CV RMSE 6.028, MAE 3.244, R2 0.434) and the tuned hyperparameters | `tune.py`, `train.py`, and the benchmark cells in `BatteryGenAI workflow.ipynb` |
| Fig. 3C, Fig. 5A-B (generated shortlist of 12) | `BatteryGen/Workflow/design.py` via `run_design.py` |
| Fig. 5F (predicted vs measured CE for AEP, EGEE, DEGEE, EPP) | `train.predict(...)` (BatteryGen guide, Step 6) |

Electrochemical measurements (Figs. 2B-D, 5C-H) are experimental and are not produced by this code.

## 7. Data

- `Moler/Predictive model/s1.csv` is the AHTech high-throughput CE dataset (572 measurements,
  180 additives). It was published with the original study in *Science Advances*
  ([10.1126/sciadv.adu4391](https://doi.org/10.1126/sciadv.adu4391)); please cite that work
  if you use it.
- The BatteryGen generator was trained on 7,116,053 molecules from Molport "All Stock",
  ChEMBL-37, ZINC, OEDB and CALiSol-23. The raw corpus is not redistributed here; the trained
  weights are on [Hugging Face](https://huggingface.co/SuLabUTD/BatteryGen).
- `best.pt` (about 480 MB) is too large for GitHub and is downloaded from Hugging Face.

## 8. License and citation

The code and model weights are released under **CC BY-NC 4.0** (see [LICENSE](LICENSE)). The
BatteryGen weights derive from the Molport catalog, which is itself CC BY-NC 4.0. MoLeR is
Microsoft's [molecule-generation](https://github.com/microsoft/molecule-generation) project
and keeps its own license.

If you use this code, please cite the paper above. Correspondence: Laisuo Su
(Laisuo.Su@UTDallas.edu).

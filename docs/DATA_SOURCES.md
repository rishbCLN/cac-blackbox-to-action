# Raw data used by the v2 runs

The raw CSVs are not in the repository (`data/raw/` is git-ignored).  The
loaders in `src/data/` take the first source that works: a local CSV in
`data/raw/<dataset>/`, then Kaggle, then UCI, then a public mirror.  Because
the source is chosen at run time, this file pins which file each dataset was
built from and how to check a local copy.

How a copy was checked (17 Dec 2026, Linux, Python 3.13): the processed split
was rebuilt from the file below and a default XGBoost was cross-validated on the
training split.  Where the cross-validated AUC equals the value stored in
`runs/v2/models/metrics.json` to full precision, the processed data are taken
to be the ones the v2 runs used.

| Dataset | File that reproduces the v2 data | Rows | SHA-256 of that file | Check |
|---|---|---|---|---|
| Adult | `datasets/adult.csv` (in this repository) | 48,842 | `853d1f1432c831de8017897f0e90df6ebe4d6b0e5cff2087944fb57bdbe644e8` | CV AUC matches (0.9135) |
| HELOC | FICO HELOC `heloc_dataset_v1.csv`; same rows as `datasets/heloc_dataset_v1 (1).csv` | 10,459 | `3ac25654f80c5ce724e2a9528e3cf3bd3f9369e44b4a5f7723eff46c330c2dfb` (copy in `datasets/` differs only in its trailing newline: `f66d77f4…`) | CV AUC matches (0.7733) |
| German | UCI Statlog German Credit, `german.data` (1,000 rows, 20 attributes, class 1/2), read with columns `Attribute1`–`Attribute20`, `class` | 1,000 | depends on how the file is written out; check by the CV AUC | CV AUC matches (0.7482) |
| Diabetes | **not pinned** | 768 | — | see below |

Notes.

* **German.** The paper's German data are the original UCI Statlog file.  The
  file `datasets/german_credit_data.csv` in this repository is a different
  version (the "South German Credit" recoding, columns `laufkont`, `laufzeit`,
  …) and is **not** what the v2 runs used.
* **Diabetes.** The zero-coded Pima file (Kaggle
  `uciml/pima-indians-diabetes-database`, also the plotly mirror) does **not**
  reproduce the stored model metric (CV AUC 0.8144 against 0.8216 stored).
  `datasets/diabetes.csv` in this repository is a version with imputed values
  (for example Insulin 169.5 where the original has 0); it was not checked.
  Diabetes appears only in the appendix.  Before a camera-ready version, put the
  exact Diabetes file used into `data/raw/diabetes/` and record its hash here.
* The processed metadata files (`runs/v2/data/processed/*_metadata.json`) are
  not in the repository.  `paper/build_v2_evidence.py` now takes the split sizes
  from `runs/v2/models/metrics.json` when they are missing.

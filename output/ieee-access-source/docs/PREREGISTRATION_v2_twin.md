# Pre-registration addendum: twin worlds and CAC-R (Phases 1 and 2)

Written on 11 December 2026, after development runs on world seeds 900 and up,
and **before** any run on the evaluation worlds 0–4. The development worlds are
never reported as evidence. Their SHA-256 hash is logged by `run_v2_twin.sh`.

## Design (fixed)

- Datasets: Adult, German, HELOC. Diabetes is left out (8 features, tiny test set).
- Evaluation worlds: seeds 0, 1, 2, 3, 4 per dataset (`src/scm/twin.py`).
  - Truth graph: the expert graph plus round(0.25 × |E|) missing edges, drawn from
    the 2× best-supported candidates on the real training rows, minus
    round(0.10 × |E|) random expert edges.
  - Truth equations are fitted on the real v2 training split. The outcome is
    drawn from a gradient-boosted classifier fitted on the same rows.
- Generated rows: training rows equal to the real training size (at most
  10,000), and 4,000 test rows. A second training sample with another seed is
  used for the shifted black box.
- Applicants: the first 60 generated test rows the black box rejects, in index
  order, in each world (300 per dataset).
- Methods: Random, Wachter, DiCE-random, MINT, CAC (expert graph), CAC-D (one
  SCM with discovered edges), and CAC-R.
  - CAC-R: 10-member search ensemble, delta = 0.1, all other settings as in CAC.
- Certificate: an independent 20-member audit ensemble. Clopper–Pearson lower
  bound at alpha = 0.05.

## Endpoints

- **Primary:** applicant-level true usability `U_true` = some plan whose actions
  are admissible and whose true result (true equations and true noise) is
  accepted by the black box. Compared with an exact McNemar test, CAC-R against
  each other method, Holm-corrected within each dataset.
- **Secondary:**
  - `first_works`: whether the applicant's top promised plan truly works.
  - `U_shift`: the true result is accepted by the shifted black box.
  - The cost of the first promised plan.
  - The true-outcome gain.
- **Certificate:**
  - Calibration of audit-ensemble agreement against true success.
  - The AUC and Brier score of agreement, compared with single-SCM replay.
  - The true success rate of plans that work in all 20 audit members, compared
    with their mean Clopper–Pearson bound.

## Hypotheses

- **H4:** Pooled over worlds, CAC-R's `U_true` is at least CAC's on every
  dataset. It is higher, at Holm p < 0.05, on at least one dataset.
- **H5:** The point-based baselines (Random, Wachter, DiCE) have `promised` >
  `U_true` on HELOC.
- **H6:** Audit-ensemble agreement predicts true success better than single-SCM
  replay (higher AUC), pooled over datasets.
- **H7:** Plans that work in all 20 audit members truly work at a rate at least
  equal to their mean Clopper–Pearson bound.

Any hypothesis that fails will be reported as failed.

## Deviations

(none yet)

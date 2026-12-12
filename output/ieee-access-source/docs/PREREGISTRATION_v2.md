# Pre-registration: CAC v2, Phase 0 reruns

Written on 10 December 2026, before any v2 run. The SHA-256 of this file is
logged at the start of every run by `run_v2_phase0.sh`. It should be committed
to git before the runs, so the timestamp is public.

## Why we are rerunning

The v1 manuscript disclosed four problems:
1. Hyperparameter tuning was triggered by test AUC.
2. Missing values were imputed before the train–test split. For Diabetes, the
   fill-value detector read all labels.
3. One CAC run on Diabetes lost 12 applicants to out-of-memory errors.
4. Three Adult baselines were missing a seed run.

v2 removes all four problems and reruns every main experiment from scratch.

## Fixed in code before the runs

| Item | v1 | v2 |
|---|---|---|
| Tuning | only if test AUC < target | always; default vs. tuned chosen on 3-fold training CV; test scored once |
| Imputation | column medians, before the split | training-split medians, after the split |
| Diabetes fill-value detector | all labels, fixed 15% purity cut-off | training labels only; exact binomial test vs. base rate (p < 1e-6) so it behaves the same on the smaller training split |
| Test share | 0.2 | 0.2 (Adult, HELOC); 0.3 (German, Diabetes) |
| Applicants explained | first 100 rejected test rows | first 500 rejected test rows, in index order (all if fewer) |
| Seeds | 42, 0–3 | 42, 0–8 (10 seeds) |
| Memory | one allocation per batch | chunked k-NN; one retry on `MemoryError`; any second failure still counts as a failure |

The method settings are **not** changed: CAC, Wachter, DiCE, Random and the grid
reference keep their v1 hyperparameters (`src/config.py`).

## Endpoints

- **Primary:** applicant-level joint usability `U = max over k plans of (R AND A)`
  at the canonical seed 42, per dataset and method.
- **Primary test:** exact two-sided McNemar test, CAC versus each baseline, at
  seed 42, with Holm correction within each dataset, alpha = 0.05.
- **Secondary:** mean, minimum and maximum usability over the 10 seeds. Also the
  paired usability gap over shared seeds, with a 95% applicant-cluster bootstrap
  interval (10,000 resamples, bootstrap seed 42).
- **Descriptive:** V, R, A, F, cost of the cheapest usable plan, model calls per
  applicant, and the objective ablations at seed 42.

## Analysis rules fixed in advance

- The denominator is always every queried applicant. Crashes, empty results and
  timeouts count as "not served". No applicant is dropped after the fact.
- A seed run that cannot finish is reported as missing, with its count. It is
  never silently replaced.
- No method hyperparameter, threshold, query rule or seed list is changed after
  results are seen. Any deviation is listed in a "Deviations" section, added
  below this line with a date.

## Hypotheses

- **H1:** On HELOC, CAC usability is higher than every baseline at seed 42
  (Holm-adjusted p < 0.05).
- **H2:** On every dataset, the proposal validity V of Wachter, DiCE and Random
  is at least as high as their usability U, and the gap is largest on HELOC.
- **H3:** CAC's 10-seed minimum usability is at least 95% on every dataset.

Any hypothesis that fails will be reported as failed.

## Deviations

(none yet)

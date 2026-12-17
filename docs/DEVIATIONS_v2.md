# Deviations and execution notes for the v2 runs

The two pre-registration documents are kept byte-for-byte unchanged, because
their hashes were logged when the runs started and the paper build checks them.
Everything that happened differently from the plan is listed here instead.

## Execution changes (the analysis is unchanged)

1. **The seed study was split across processes (11 December 2026).** The
   10-seed study (`experiments/06_significance.py`) first ran as one process.
   After Adult, German and HELOC seeds 42 and 0 had finished, the remaining
   seeds were split across parallel processes, each writing to its own folder
   under `runs/v2/par/`.
   - Every (dataset, method, seed) cell is fully determined by its seed:
     methods are rebuilt with `random_state=seed`, and DiCE receives the seed
     per call.
   - The split therefore changes the wall-clock time, not the results.
   - Partial seeds that were interrupted were rerun from scratch. No partial
     result was kept.
   - The per-folder results were merged by their (dataset, method, seed)
     keys.
2. **Thread count.** Processes were restarted with `OMP_NUM_THREADS=1`,
   because thousands of tiny tree predictions were about 10× slower with a full
   OpenMP pool per process. Tree predictions do not depend on the thread
   count.
3. **The ablation (`experiments/03_ablation.py`) was restarted from scratch**
   single-threaded, for the same reason.
4. **The known-SCM audit first failed** because the synthetic datasets had not
   been built in the v2 data folder. They were built (deterministically, from
   their generators) and the audit was rerun. `run_v2_audits.sh` now builds them
   first.

## Additional, exploratory analysis (not pre-registered)

- `experiments/11_real_certificates.py` gives every seed-42 real-data plan a
  certificate, and runs CAC-R on the real German and HELOC applicants. It is
  reported as descriptive only.
- The twin analysis also reports which plans act on the parent of an edge that
  the truth added (`touches_added_edge`). This explains the Adult result.

## Hypotheses

None of the hypotheses, endpoints, thresholds, seeds, query rules or method
settings were changed.

## Exploratory additions (14 December 2026; not pre-registered)

Added after the pre-registered study was complete, to test whether the
twin-world results depend on how the original truth was built. They change none
of the pre-registered results.

1. **Probabilistic causal recourse baseline (`prob`).** In the style of Karimi et
   al. (NeurIPS 2020): the graph is the fixed expert graph, equation uncertainty
   is a 10-member bootstrap ensemble without edge discovery, and the plan is the
   cheapest grid action whose result the black box accepts in the method's own
   SCM and in at least 90% of the members (the same `1 - delta` as CAC-R). Code:
   `src/methods/prob_recourse.py`. Run on the original twin worlds (seeds 0-4),
   which are rebuilt deterministically; a check confirmed identical AUCs, edges
   and MINT plans.
2. **Stress twin worlds (`--stress`).** Same protocol, but the truth (i) adds
   edges drawn uniformly from all admissible pairs, not the best-supported ones;
   (ii) uses degree-2 polynomial ridge / logistic equations instead of
   gradient-boosted trees; (iii) adds one hidden confounder to the noise of two
   continuous non-root nodes. Seeds 0-4, all methods.
3. Script: `run_v2_review.sh`; tables: `paper/build_review_evidence.py`.

## Exploratory analyses E1 and E2 (15 December 2026; not pre-registered)

Added during manuscript revision. They change none of the pre-registered results.
Script: `run_v2_exploratory.sh` (experiment `experiments/12_exploratory.py`);
tables: `paper/build_exploratory_evidence.py`; outputs:
`runs/v2/results/exploratory/`.

1. **E1, PROBE-style baseline (`probe`, `src/methods/probe.py`).** A black-box
   re-implementation of Pawelczyk et al. (ICLR 2023): the Wachter baseline's
   L-BFGS-B search plus `lambda_IR * max(0, IR - r)`, where `IR` is the share of
   `S = 100` Gaussian implementation-noise draws (`sigma = 0.05` in range-scaled
   units, fixed per applicant) under which the model rejects the point; target
   rate `r = 0.1`. Inside the optimiser the indicator is a steep sigmoid (a step
   function has a zero finite-difference gradient); acceptance uses the hard
   estimate. `lambda_IR` is chosen per dataset from {1, 5, 10} on 20 rejected
   real *training* applicants. Run on the real seed-42 applicants, the original
   twin worlds and the stress twin worlds.
2. **E2, ensemble size and delta.** On the original twin worlds (seeds 0-4),
   CAC-R at (M, delta) in {(5, 0.1), (10, 0), (10, 0.1), (10, 0.2), (20, 0.1)},
   and certificates with M' in {10, 20, 40}. The search pool is a 20-member
   ensemble built exactly as before, so its first 10 members are the
   pre-registered search ensemble; the audit pool has 40 members whose first 20
   are the pre-registered audit ensemble. The full 3 x 3 grid of the revision
   plan and the stress worlds were not run for E2 (compute); the builder checks
   that the re-run methods reproduce every pre-registered twin outcome and
   certificate count.

## Reviewer checks (17 December 2026; not pre-registered)

Added after an internal reviewer-style pass. They change none of the
pre-registered results. Script: `run_v2_review_checks.sh` (experiment
`experiments/13_review_checks.py`); tables: `paper/build_reviewer_evidence.py`;
outputs: `runs/v2/results/review/`.

1. **Certificate comparators.** Every twin-world plan is re-scored with the
   continuous single-SCM score `p_own`, the 10 search members CAC-R used, and a
   new 20-member equation-only audit ensemble (expert graph, bootstrap
   equations, seed 60000 + world). AUCs get applicant-cluster bootstrap
   intervals (10,000 resamples within worlds). Within-method AUCs are reported.
2. **Search versus audit ensemble.** Agreement and Clopper-Pearson bounds of the
   search members against the first 10 audit members, for CAC-R and the other
   methods.
3. **Safety-margin baselines.** `MINTMethod` and `ProbRecourseMethod` take a
   `margin` (default 0, the pre-registered behaviour); `mint_m05`, `mint_m10`,
   `prob_m05` require `p+ >= tau + margin` at every approval check. Run on the
   original worlds, and `mint_m05`, `prob_m05` on the stress worlds; McNemar,
   Holm over the two comparisons per dataset, metric and kind of world.
4. **Certificate in the stress worlds** from the stored stress plans (no new run).
5. **Expert graphs and action rules** tabulated from `data/scm/*.json` and
   `cost_models.csv`.

The builder checks that every method re-run with margin 0 reproduces the stored
plans, outcomes and certificate counts of experiment 09 exactly.

Run note: experiment 13 ran four processes at a time until the machine ran low
on memory; the remaining stress-world jobs were rerun two at a time
(`JOBS=2 bash run_v2_review_checks.sh`). Each job writes its own file only when
complete, so no partial output was used.

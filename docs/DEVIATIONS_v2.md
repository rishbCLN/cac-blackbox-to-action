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

## Corrections after review (17 December 2026; not pre-registered)

A review of the code found that the three point-based baselines did not get
the same action rules as CAC, although the paper said they did. These changes
follow from that review.

1. **Action rules for the point-based baselines.** In the v2 runs, Random,
   Wachter and DiCE-random kept immutable features fixed but did not enforce
   the action limit (at most 3 changed features) or the allowed directions.
   Their plans that broke a rule were counted as not actionable, so their
   usability mixes replay failures with rule violations. `src/methods/base.py`
   now clips each change to its allowed direction and keeps only the 3 largest
   normalised changes; Wachter re-optimises over the kept features. The switch
   `CAC_BASELINES_RESPECT_ACTION_RULES=false` restores the v2 behaviour.
   Tests: `tests/test_action_rules.py`.
2. **Twin worlds rerun for the baselines only.** Random, Wachter and
   DiCE-random were rerun with the rules in all 15 original and 15 stress
   worlds (`run_fix_twin.sh`), with the same applicants. All other methods keep
   their v2 plans; `tools/merge_fixed_twin_baselines.py` checks that the
   applicants match. Results are in `runs/v2_fix/results/`, and
   `paper/build_fix_evidence.py` checks that the other methods' rows are
   unchanged. In the Adult stress worlds the Linux black box rejects a slightly
   different set of applicants (4 of 300 differ, in worlds 0, 1 and 4), so
   there every method is compared on the 296 applicants both runs share; the
   dropped records are listed in `runs/v2_fix/results/twin/applicants_dropped.json`.
   All other datasets and variants have identical applicants.
3. **Platform.** The rerun ran on Linux; the v2 runs ran on Windows. With the
   old rules, Random and DiCE-random reproduce their v2 twin plans exactly on
   Linux. Wachter (L-BFGS-B with finite differences) does not; world 0 of each
   dataset was rerun with the old rules to measure this (macros `FixPlat*`).
4. **Real data rerun for the baselines only.** Random, Wachter and DiCE-random
   were rerun on Adult, German and HELOC with the action rules, at seed 42
   (experiment 02) and all ten significance seeds (experiment 06), using the
   pre-registered black boxes from `runs/v2/models` (their test accuracy and
   AUC match `metrics.json` exactly) on Linux. CAC, MINT-style and the grid
   reference keep their v2 rows; Diabetes was not rerun and keeps all v2 rows.
   Merged results are in `runs/v2_fix/results/real/`
   (`tools/merge_fixed_real_baselines.py`); the paper's real-data table shows
   the rerun baseline rows and `actionlimit` the v2 ones. The real-data paired
   tests stay descriptive, because CAC is graded by its own SCM. Each
   experiment 06 job was started with that seed's v2 CAC rows already in its
   results folder, because the script needs CAC for its paired tests; CAC was
   therefore skipped, not rerun. `06_significance.py --aggregate-only` was then
   run on the merged folder.
5. **Certificate analyses unchanged.** The calibration, AUC and selection
   analyses in the paper use the v2 plans of all methods, including the
   baselines' v2 plans. `10_twin_analysis.py` on the merged files recomputes
   them with the rerun baselines (`runs/v2_fix/results/twin/certificate*.csv`);
   the pooled AUC of the certificate changes by less than 0.001, and that of
   single-SCM replay rises by about 0.02 (0.572 to 0.589; stress 0.578 to 0.600).
6. **True-outcome gain reported.** This pre-registered secondary endpoint
   (`first_gain` in `10_twin_analysis.py`) was computed but not reported in the
   first draft. It is now in the paper (Table `gain`); on Adult the point-based
   plans raise the true outcome more than CAC and CAC-R.
7. **Hypothesis H5** is re-evaluated with the rerun baselines and reported both
   ways in the paper.
8. **Wording.** "U shift" is renamed "U retrain" (a black box retrained on an
   independent sample from the same world, not a distribution shift); the
   certificate's ranking advantage over the search ensemble is attributed to
   ensemble size; the stress worlds are described as mostly testing the equation
   family and the confounder, since most of their random edges are weak.
9. **Selection-bias check (exploratory).** From the stored review plans, which
   keep every search and audit member's verdict, each applicant's plan is
   picked by search-ensemble agreement among all methods' promised plans, and
   its search agreement, held-out audit agreement and true success are compared
   (`winner` table in `paper/build_fix_evidence.py`). No new runs.
10. **Graph-error worlds (exploratory, new runs).** `build_twin(..., graph=True)`
    and `09_twin_worlds.py --graph`: added edges drawn uniformly from the
    admissible pairs with a continuous child, each given a fixed standardized
    effect of 0.5 on top of the equation fitted on real data; 10% of expert
    edges reversed; same equation family as the methods and no confounder.
    Random, DiCE-random, MINT-style, CAC, CAC-D and CAC-R were run in five
    worlds per dataset (seeds 0-4, 60 applicants each); Wachter was left out
    for run time. Results in `runs/v2_fix/results/twin/*_graph*`.
11. **Platform check files.** World 0 of each dataset and variant was rerun
    with the old rules on Linux (Wachter, and Random and DiCE-random for the
    original worlds); the plans are in `runs/v2_fix/results/platform/`.
12. **Stricter HELOC action rules (exploratory sensitivity).**
    `CAC_HELOC_STRICT_RULES=true` makes NumInqLast6M, NumTradesOpeninLast12M
    and NumTotalTrades increase-only and makes PercentTradesNeverDelq
    non-manipulable (also in the SCM). All HELOC twin, stress and graph-error
    worlds (seeds 0-4) were rerun with every method under it; the default
    (false) reproduces v2. Results in `runs/v2_fix/results/twin/*_strict*`.
    Adult's rules were not tightened.

## Pima Diabetes removed (18 December 2026)

The real-data pre-registration (`docs/PREREGISTRATION_v2.md`) covered four
datasets, including Pima Diabetes. Diabetes is no longer reported: changing
glucose, blood pressure or body mass is not an action that recourse can
recommend, so its results do not bear on the paper's question. The paper says
so in Section IV. Its loader, cost model, expert graph, data files, trained
models, figures and appendix table were removed from the repository, and
`DATASETS` in `src/config.py` now lists Adult, German and HELOC only.

The saved pre-registered results in `runs/v2/results/` still contain the
Diabetes rows; `paper/build_v2_evidence.py` runs every consistency check on all
saved rows and then restricts the tables and numbers to the three datasets.
None of the reported results for Adult, German or HELOC changes. Diabetes was
never part of the twin-world study.

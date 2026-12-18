# Causal Actionable Counterfactuals (CAC)

## v2: certified causal recourse (IEEE Access manuscript)

The root [`main.tex`](main.tex), *When Valid Counterfactuals Fail as Actions:
Certified Causal Recourse Under Model Uncertainty*, reports the v2 study. Every
number in it comes from `runs/v2` through `paper/build_v2_evidence.py`, which
checks the numbers as it generates them.

- **Phase 0: hygiene rerun** (`run_v2_phase0.sh`, `docs/PREREGISTRATION_v2.md`).
  - Tuning never looks at the test split, and imputation happens after the split.
  - Up to 500 applicants per dataset and 10 search seeds; all 240 runs completed.
- **Twin worlds** (`run_v2_twin.sh`, `docs/PREREGISTRATION_v2_twin.md`).
  - A hidden true SCM, fitted to real data with a perturbed graph and stored
    noise, judges every plan (`src/scm/twin.py`, `experiments/09_twin_worlds.py`).
- **CAC-R** (`src/methods/robust.py`).
  - Searches over a bootstrap ensemble of plausible SCMs.
  - Gives each plan a Clopper–Pearson certificate from an independent audit
    ensemble.
- **Audits** (`run_v2_audits.sh`, `experiments/11_real_certificates.py`).
  - A refitted SCM, closed-form synthetic worlds, and certificates for the
    real-data plans.

The demo (`python -m demo_v2`, http://127.0.0.1:8600) shows the v2 results.
It adds CAC-R as a fifth method, a "works in K of 20 plausible worlds" certificate
on every piece of advice, and a **Hidden truth** view with the twin-world results.
Run `python -m demo_v2.precompute` once so that the first clicks are instant.

`make v2` reruns everything, and `make v2-paper` rebuilds the numbers and the
PDF. Execution notes are in `docs/DEVIATIONS_v2.md`, and build and upload
details are in [`paper/ACCESS_README.md`](paper/ACCESS_README.md).

The text below describes the original (v1) project.

**Black Box → Actionable Insight.** When a model rejects someone, the usual
counterfactual explanation tells them the nearest input that would flip the
decision. That advice can flip the model and still describe a world that could
never come about — it asks for the impossible, or it ignores that changing one
thing changes others. This project separates the three things recourse actually
needs and measures them independently:

- **Valid** — the plan flips the black box *as named*, before the world reacts.
- **Causal** — it still flips the box once a structural causal model propagates
  the declared change into its consequences (replayed-action success).
- **Actionable** — a real person could carry it out.

A plan is **usable** when it is *causal and actionable* — the primary endpoint.
Proposed-state **validity** is reported beside it as the floor the field usually
stops at, and **state fidelity** (how closely a plan's proposed state matches the
one the causal model actually produces) is reported as a separate quality rather
than a gate. Across four public datasets every method we test clears validity, yet
usable recourse ranges from **13% to 100%** — a gap that validity-only evaluation
never sees. **CAC** closes it by searching for an *action* and scoring it through
the causal model, so it can never propose a world its own model disowns.

---

## Quickstart

```bash
# 1. install (Python >= 3.10; verified on 3.12 and 3.14)
pip install -r requirements.txt          # or: conda env create -f environment.yml

# 2. run the whole deterministic pipeline: data -> models -> results -> figures
make all                                  # or: bash run_all.sh

# 3. build the paper (needs a TeX Live install: pdflatex + bibtex)
make paper                                # writes paper/main.pdf

# 4. explore the results interactively
make app                                  # or: python -m streamlit run app/app.py

# 5. live demo v2: pick a rejected person, press "Do it" on each advice, watch it hold or break
make demo                                 # or: python -m demo_v2  ->  http://127.0.0.1:8600
```

No paid APIs, no keys, no network calls at evaluation time. Every dataset is
public (fetched via `ucimlrepo`/`kagglehub`), every model runs locally, and the
pipeline is deterministic (`random_state=42`), so `make all` reproduces every
number in the paper.

> **Windows:** run through Git Bash or WSL, and run from the **project root**
> (`cac-blackbox-to-action/`). A stray `src` package elsewhere on `PYTHONPATH`
> can otherwise shadow this project's `src/`; the entry scripts and `run_all.sh`
> guard against this by pinning `PYTHONPATH` to the project root.

---

## What's in here

```
src/            the library: data, model, scm, cost, methods, evaluation, viz
experiments/    01 train boxes · 02 compare methods · 03 ablation · 04 robustness · 05 qualitative · 06 significance · 07 de-circularized audit · 08 known-SCM worlds
paper/          legacy modular manuscript, plus the verified Access evidence builder, generated tables and journal assets (new entry point: repo-root main.tex)
notebooks/      01 EDA · 02 SCM · 03 methods · 04 results  (read the stored artifacts)
app/            Streamlit demo over the stored results (never calls the black box)
user_study/     consent.md · questionnaire.md · analysis.py  (protocol + synthetic analysis)
results/        every generated artifact (CSVs + joblib), the single source of truth
models/         trained black boxes, SCMs, encoders (regenerated by `make all`)
tests/          pytest suite (414 passing, 2 skipped, 1 failing only on the unpinned Diabetes raw file; see Corrections after review)
```

The data flow is one-directional: experiments write to `results/`; the notebooks,
the app, the paper tables, and the figures **read** from `results/` and never
recompute. This keeps the demo and notebooks fast and keeps the black box
untouched by anything downstream of training.

## The method, briefly

CAC searches over **actions** — sets of at most three interventions
`do(X_S = v_S)` on features the applicant controls — using a gradient-free
elitist population search. The search is gradient-free by necessity: the black box
is opaque (only `predict`/`predict_proba`), the choice of which features to act on
is a discrete subset selection with no derivative, and the causal model is
piecewise-constant wherever a parent is categorical, so a finite-difference
gradient through it is zero almost everywhere. Each candidate is scored on the
record its structural causal model *produces*, jointly minimising four terms:
validity, effort (cost), feasibility, and plausibility (weights
`1.0 / 0.6 / 0.3 / 0.2`). Because scoring runs through the causal model, causal
validity is structural — a property of the search space — rather than a soft
penalty that can be traded away. See `paper/sections/08_method.tex` and
`src/methods/cac.py`.

## Datasets and black boxes

Adult (income), German Credit, HELOC (home-equity credit), and the Pima diabetes
set. The primary black box is XGBoost, the secondary an MLP; both expose only
`predict` / `predict_proba` — no method inspects trees, gradients, or feature
importances. Held-out performance is in `paper/tables/blackbox_performance.tex`.

## Causal validity without circularity

Scoring a plan only through the same structural model CAC optimises against is a
circular test, so causal validity is audited two further ways the search never
sees:

- **Independent FCM (`experiments/07_decircular_audit.py`).** The structural
  equations are re-fit on a held-out split disjoint from the one the method used,
  and every method's plans are re-scored through that independent model.
- **Known-ground-truth worlds (`experiments/08_known_scm.py`).** Two synthetic
  datasets are generated from fully known structural equations — `synth_reach`,
  where every rejection has a reachable, budget-feasible fix, and `synth_block`,
  where some rejections can only be undone by moving a non-manipulable ancestor —
  and declared actions are replayed through the exact analytic SCM.

Usable rate is therefore reported under the **specified** SCM, an **independent**
FCM, and the **true** SCM. CAC and the cost-optimal causal baseline **MINT**
(minimal-cost causal intervention, scored by identical cost accounting) are
expected to fall below perfect causal validity under an auditor they did not
optimise against — that lower number is the honest one, and `synth_block` keeps
the genuinely unreachable cases visible instead of papering over them.

## Statistical validity

Headline rates come from a stochastic search, so `experiments/06_significance.py`
repeats the whole comparison across five seeds
(`SIGNIFICANCE_SEEDS = 42, 0, 1, 2, 3`). Two different questions are kept apart:

- **Does the optimiser wobble?** Each rate's mean with a 95% Student-*t* interval
  over the five seeds measures search/seed stability — not applicant uncertainty —
  and `paper/tables/significance.tex` is captioned as such.
- **Is CAC better per applicant?** Significance is tested at the level of the
  **applicant**, the unit that actually generalises. The paired **exact McNemar
  test** compares one prespecified usable/not-usable outcome per applicant at the
  canonical seed (42); the usable-rate gap is sized by a **cluster bootstrap** over
  applicants (each applicant's mean rate across the seeds), so repeating identical
  seeds can no longer inflate significance. The baseline family per dataset is
  corrected with **Holm's step-down** rule, in
  `paper/tables/significance_tests.tex`.

This study is part of the reproducible build — `make all` and `run_all.sh` run it,
and `make significance` runs it on its own. The run is resumable — it appends
per-seed rows to `results/significance_runs.csv` and skips cells already on disk —
so it can also be run dataset by dataset.

---

## Design decisions and scope

Some choices are worth stating explicitly, either because a reader might expect a
different default or because they bound what the results claim.

1. **The search operators are a design choice, not a tuned optimum.** The
   objective (four terms, their weights, and intervention-through-SCM scoring) is
   the substance; the specific operators (elitist population, crossover, Gaussian
   jitter, set mutation, legalisation) are the standard toolkit for a mixed
   discrete–continuous space, and none of the claims depend on the search finding
   a global optimum — only on the representation, which makes a causally
   impossible plan un-scoreable. Rationale in `paper/sections/08_method.tex`.
2. **Four datasets, including Pima diabetes.** The diabetes label is inverted so
   the favourable class is *no diabetes* (`no_diabetes = 1 - Outcome`), and a
   class-conditional imputation that would have leaked the label into `Insulin`
   and `SkinThickness` is removed before the split (`src/data/load_diabetes.py`).
3. **The Adult SCM has 10 nodes and 25 edges**, chosen so the target is reachable
   from the actionable set through realistic mediators.
4. **The German and HELOC graphs are imperfect, and reported as such.** Credit
   features are densely inter-correlated; a parsimonious hand-drawn graph omits
   real dependences (German supports 18/37 asserted edges, HELOC 18/28). We keep
   the graphs rather than densifying them to pass the tests, report the validation
   in full (`paper/tables/scm_validation.tex`, appendix), and show under graph
   perturbation that CAC degrades gracefully rather than depending on a perfect
   graph.
5. **Per-record, not per-suggestion, headline rates.** A method is credited on a
   record if *any* of its `k=5` suggestions is usable (a person needs one plan they
   can follow). Per-suggestion audits are retained for the appendix and ablation.
6. **Two cost-ratio definitions.** Cost is reported both against the cheapest
   *oracle* flip on the same record (`Cost/Oracle`, main table) and against CAC's
   own full objective (`Cost/CAC`, ablation). Both appear because they answer
   different questions; captions state which is which.
7. **The budget is derived, not hard-coded.** The normalising budget is the summed
   cost of a dataset's three most expensive admissible actions (§7.2), computed per
   dataset.
8. **`LevelEncoder`, not `LabelEncoder`.** Ordinal features use a custom
   level-aware encoder that preserves order and admissible direction.
9. **Two-space representation.** The pipeline keeps a raw feature view and an
   encoded view with explicit `encoded_bounds`, so the SCM and the cost model can
   each work in the space natural to them.
10. **Streamlit for the demo.** The interactive explorer over the stored results
    is built with Streamlit.
11. **Notebooks shipped unexecuted.** No Jupyter kernel is installed in the build
    environment, so the four notebooks ship with empty outputs; their code is
    smoke-tested as scripts. Run them locally to populate outputs.

## User study

`user_study/` ships a **protocol**, not collected data: an ethics checklist and
consent form (`consent.md`), the instrument (`questionnaire.md`), and an analysis
script (`analysis.py`). With no real responses, `analysis.py` generates a
deterministic, honest-by-construction **synthetic** response set so the analysis
runs end to end; point it at a real CSV with `--responses` to analyse a real
study. The synthetic responses are a demonstration of the pipeline, not evidence,
and the generated table's caption says so.

## Corrections after review (December 2026)

The point-based baselines (Random, Wachter, DiCE-random) now enforce the same
action limit and allowed directions as CAC. `CAC_BASELINES_RESPECT_ACTION_RULES=false`
restores the behaviour of the pre-registered v2 runs. `bash run_fix_twin.sh`
reruns the three baselines in the twin and stress worlds, merges them with the
v2 plans of the other methods into `runs/v2_fix/results/`, and regenerates the
paper's corrected tables with `paper/build_fix_evidence.py`. What changed and
why is listed in `docs/DEVIATIONS_v2.md`; where the raw data came from is in
`docs/DATA_SOURCES.md`.

## Tests

```bash
make test          # or: python -m pytest -q
```

414 passing, 2 skipped and 1 failing in the 18 December 2026 run (Linux, `CAC_DATA_PROCESSED` and `CAC_MODELS_DIR` pointing at the processed data and black boxes committed under `runs/v2/`). The failure, `test_diabetes_detector_finds_all_five_fill_values_from_training_rows`, depends on which Diabetes raw file is downloaded, because the raw files are not pinned. The two skips are a single-action oracle plan with no sub-plan to drop and the ablation check when `ablation_headline.csv` is absent. Every module under `src/` has a corresponding test. The XML report is in `paper/verification/pytest.xml`.

## License

MIT — see [`LICENSE`](LICENSE).

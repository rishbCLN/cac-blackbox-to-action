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

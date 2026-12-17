# Gap-fix orchestration file: fixes for every reviewer gap

Paper: "When Valid Counterfactuals Fail as Actions: Certified Causal Recourse Under Model Uncertainty" (revised main.pdf, 18 pages).
Source of the gaps: `CAC_ieee_reviewer_passes.md`, which covers sections 3 to 8: N1–N9, A1–A3, the earlier items #3 and #5–#16, and S1–S7, C1–C6, X1–X5, R1, P1–P4 and O1–O6.
Prepared 16 Dec 2026. Written for Claude Code running Opus 5.5 at medium effort. Every decision is already made, so the agent only has to execute.

---

## 0. Rules for the agent (read once, follow throughout)

1. **No internet.** Don't fetch, search, `curl` or `pip install` anything to look things up. Everything you need is in this file and in the repository. If something is missing, write `% TODO(human): ...` in the LaTeX and list it in the final report.
2. **Never invent a citation or a bibliographic detail.** Cite only keys that already exist in the paper's `.bib`. Where this file writes `\cite{K7}` and similar, substitute the real key that Step 0 records.
3. **Never type a result number by hand.**
   - Every new number comes from a script in `analysis/gapfix/`, which writes LaTeX macros (`\GF...`) and table files.
   - The paper `\input`s those files.
   - Counts that are facts about the setup (5 worlds, M = 10, k = 5) may stay as literals, as they already are in the paper.
4. **Don't touch the two pre-registration documents** or anything their hashes cover. After every batch, run the repo's hash check (Step 0 finds the command).
5. **Don't change existing results.** Every existing table cell and headline number stays the same. New analyses are labelled "Exploratory, not pre-registered." in their captions.
6. **Work in the order of this file.** Commit after each item with the message `GF-<ID>: <short title>`, for example `GF-O1: qualify real-data headline`.
7. **Handle each `DECISION` block the same way.** Use the recommended option unless the human wrote another choice next to it. At a `STOP` block, stop and report.
8. **Edit by anchor.** Anchors are quoted from the PDF, and the LaTeX may differ in macros or line breaks.
   - To find an anchor, `grep -n` a distinctive 4 to 6 word fragment of it in the `.tex` files.
   - Keep the source's own macros. In the new LaTeX below, `\SCM` stands for whatever the source writes for the structural causal model symbol M. Replace `\SCM` with that macro.
   - `TABn` stands for the label of Table n (Step 0 records these).
9. **Save credits.**
   - Don't print whole files, tables or logs to the console; use `head`, `tail` and `grep`.
   - Don't re-read this file once you have started; work from the item you are on.
   - Run long jobs in the background with logs, and check them with `tail -5`.
10. **Pages.** Keep the main text at 20 pages or less. New tables go to a new Appendix B ("Additional analyses"), except the two this file places in the main text. If the main text passes 20 pages, move those two to Appendix B as well.
11. **Leave three items alone.** Don't change the Acknowledgment's AI-tool sentence, the author list, or the abstract except where an item below names the abstract. The human is handling those separately.

---

## 1. What this file fixes (gap ID → work item)

| Gap | Priority | Kind | Work item |
|---|---|---|---|
| O1 real-data headline graded by its own M | high | text + existing numbers | A1 |
| C1 expert graphs and action rules not shown | high | script from repo config + text | A2 |
| R1 Karimi et al. [7] LCB constraint | medium-high | text | A3 |
| S1 "Coverage" mislabelled; "Proposition 2 allows" | high | text + table header | A4 |
| O2 conclusion "held against the hidden truth" | medium-high | text | A5 |
| O3 "outperforms every causal alternative" | medium | text | A6 |
| O4 CAC-R judged by its own model class on real data | medium | text | A7 |
| O5 pre-registration is self-held | medium-low | text (git facts) | A8 |
| O6 smaller overstatements, title | low | text | A9 |
| N7 ceiling on three real datasets | medium | text | A10 |
| N8 what Q conditions on | low-medium | text | A11 |
| N9 + S4 practical use of the bound; selection among plans | medium | text + one macro | A12 |
| S6 single data split | low | text | A13 |
| S7 conformal wording | low | text | A14 |
| C3 [7]'s impossibility result | medium | text | A15 |
| C2 categorical counterfactual assumption | medium | text (from code) | A16 |
| C5 Table 15 tests not named | low-medium | text (from code) | A17 |
| C6 linear edge test; mild confounder | low | text | A18 |
| X3 how weights were chosen | low-medium | text (from pre-reg doc) | A19 |
| X4 CAC-R missing from real benchmark / Adult | low | text | A20 |
| X5 code archive and HELOC access | low | text + TODO(human) | A21 |
| N4 re-implemented baselines, no ROAR | medium | text | A22 |
| P3 contradictory Prob. sentence | low | text | A23 |
| P4 Proposition 1 norm | low | text | A24 |
| #5 two wrong cross-references | low | text | A25 |
| #6 notation clashes M′ and S | low | text | A26 |
| #7 "MINT" shorthand | low | text | A27 |
| #8 Athey sentence | low | text | A28 |
| #9 leftover PROBE "If…" sentence | low | text | A29 |
| #10 duplicate Carrizosa sentence | low | text | A30 |
| #11 reference details | low | .bib | A31 |
| #12 Table 1 column name | low | text | A32 |
| #13 V-J script list | low | text | A33 |
| #16 DOI header line | low | text | A34 |
| A2 grammar (three sentences) | low | text | A35 |
| #3 origins paragraph cites about 30 papers | medium | DECISION H1, then text | A36 |
| P1, P2, #14 figure readability | low-medium | plotting code | A37 |
| N1 certificate vs stronger comparators | high | saved runs (replay only) | B1, B2, D1 |
| S2 per-method AUC | medium-high | saved runs | B1, B3, D1 |
| S3 AUC intervals | medium | saved runs | B2, D1 |
| N2 held-out audit vs search-ensemble bound | high | saved runs (replay only) | B1, B4, D2 |
| N5 clustered calibration intervals | medium | saved runs | B5 |
| S5 world-to-world spread | medium | saved runs | B6, D3 |
| C4 true outcome change | medium | saved runs (replay only) | B1, B7, D4 |
| X1 action-rule failures by rule | medium-high | saved runs | B8, D5 |
| X2 costs on common applicants | low-medium | saved runs | B9, D5 |
| N3 expert-graph CAC-R ablation | medium-high | **new run** | C1, D6 |
| N6 runtime and hardware | medium | **small new run** | C2, D7 |
| #15 / A1 author photos | low | human | checklist |
| A3 list of updates (only if resubmitting after an IEEE Access rejection) | — | human | checklist |

Order: Step 0 (map), Batch A (text, cheapest), Batch B (scripts on saved runs, one replay pass), Batch C (new runs, started early in the background), Batch D (put results into the text), then build and check.

**Start the long run early:** right after Step 0, do item C1's regression check and start C1 in the background, then do Batches A and B while it runs.

---

## 2. Decisions for the human (agent: use the recommended option unless the human wrote another)

### DECISION H1: Which papers stay in the origins paragraph (gap #3)
The first paragraph of Section II ("This work builds on four lines of research…") cites about 30 papers. Keep only the papers one of the authors actually read while forming the idea.
- Human: write the citation keys to KEEP here: `____`
- If this is blank: **skip A36**, leave the paragraph unchanged, and list "H1 not answered" in the report.

### DECISION H2: Where the expert graphs came from (gap C1)
For each dataset, write one line, either "adapted from <bib key>" (a key already in the .bib) or "drawn by the authors from domain knowledge":
- Adult: `____`  German: `____`  HELOC: `____`  Diabetes: `____`
- If blank: the agent uses a code comment or README line that names a source only if that source is already in the .bib. Otherwise it leaves `% TODO(human): source of the <dataset> expert graph` and lists it in the report.

### DECISION H3: Title word "Certified" (gap O6)
- **Recommended: keep the title.** III-G already defines "certified" statistically.
- Alternatives: "…: Statistically Certified Causal Recourse Under Model Uncertainty" or "…: Ensemble-Certified Causal Recourse Under Model Uncertainty".
- Human's choice: `____` (blank = keep)

### DECISION H4: Which new runs to do (Batch C)
- **Recommended:**
  - C1 (CAC-R with the expert graph only, original and stress twin worlds): yes.
  - C2 (timing on 50 HELOC applicants): yes.
  - C1-optional (Prob. with discovered graphs, which completes the 2×2 design): only if C1's estimated time is under 12 hours.
  - ROAR-style baseline: no (A22 covers it in text).
- Human's choice: `____` (blank = recommended)

---

## 3. Step 0: map the repository and write the adapter (do this first; about 20 minutes)

Every later script uses one file, `analysis/gapfix/adapter.py`, which wraps the repo's existing functions. Nothing else in `analysis/gapfix/` should know the repo's internals. This keeps later steps mechanical.

### 0.1 Find things (run these, read only the matches)

```bash
git status --short | head; git log --oneline | head -5
ls; ls */ | head -80
grep -rn "def .*replay\|def .*abduct\|def .*do_action\|def .*intervene" --include=*.py . | head -20
grep -rn "def .*ensemble\|bootstrap" --include=*.py . | grep -i "def " | head -20
grep -rn "def .*clopper\|beta.ppf\|def .*certif" --include=*.py . | head
grep -rn "def .*mcnemar\|def .*holm" --include=*.py . | head
grep -rn "twin\|stress" --include=*.py -l . | head -20
grep -rn "expert" --include=*.py --include=*.yaml --include=*.yml --include=*.json -l . | head -20
grep -rn "newcommand" --include=*.tex --include=*.py . | head -10      # how numbers reach the paper
grep -rn "\\\\label{tab:" --include=*.tex . | head -40
grep -n "^v2\|^v2-paper\|^test\|^[a-z0-9_-]*:" Makefile | head -40
ls paper* tex* manuscript* 2>/dev/null | head
find . -iname "*prereg*" -o -iname "*pre-reg*" -o -iname "*preregistration*" | head
grep -rn "sha256\|hashlib" --include=*.py . | head -5
```

### 0.2 Write `analysis/gapfix/REPO_MAP.md` with these slots filled (short lines only)

```
PAPER_DIR=            # folder with main .tex
TEX_FILES=            # main.tex and any \input'ed section files
GEN_DIR=              # where generated macros/tables live (create paper/generated/ if none)
NUMBERS_CMD=          # command that regenerates paper numbers (e.g. make v2-paper)
TEST_CMD=             # e.g. pytest -q
HASH_CHECK_CMD=       # command or function that verifies pre-registration hashes
ARTIFACT_DIR=         # where saved run outputs live
TWIN_RUN_CMD=         # how a twin-world method run is launched (one dataset/world)
TWIN_EVAL_FN=         # function that turns plans into Promised/U own/U true/First/U shift/Cost
ENSEMBLE_BUILDER=     # function that builds CAC-R's search and audit ensembles
ENSEMBLE_SEEDS=       # how member seeds are derived (search vs audit), to pick a non-overlapping base
REPLAY_FN=            # abduction + do-action replay
RULES_FN=             # action-rule check A(x,a) and its components
MCNEMAR_FN=, HOLM_FN=, PFORMAT_FN=   # reuse for tests and p-value formatting (e.g. 1.79×10^-7)
SCM_MACRO=            # LaTeX used for the SCM symbol M
LABELS: TAB1= TAB3= TAB7= TAB9= TAB11= TAB12= TAB15= TAB16= TAB17= TAB21= FIG3= FIG4= FIG5=
SECTION_REF_STYLE=    # e.g. Section~\ref{sec:twin} or literal "Section V-D"
CITE_KEYS: K7= (Karimi 2020 imperfect causal knowledge) K25= (Upadhyay ROAR) K26= (Pawelczyk PROBE)
           K30= (Angelopoulos & Bates conformal) K31= (Athey WGAN) K59= (FICO HELOC)
PLOT_FILES:           # scripts that draw Fig. 4 and Fig. 5
TABLE_GENERATORS:     # scripts/functions that write Tables 11, 12, 16, 21
```

If a slot can't be found after these greps plus one more targeted grep, write `UNKNOWN` and continue. Only stop if REPLAY_FN, ENSEMBLE_BUILDER or ARTIFACT_DIR is UNKNOWN; in that case report.

### 0.3 Write `analysis/gapfix/adapter.py` (the only repo-specific code)

Implement these functions by calling the repo's own code. Don't reimplement anything the repo already has.

```python
"""Adapter between the repo and the gap-fix analyses. Only this file knows repo internals."""
from dataclasses import dataclass
from typing import Callable, Optional
import pandas as pd

DATASETS_TWIN = ["adult", "german", "heloc"]       # use the repo's own dataset ids
WORLD_SEEDS = [0, 1, 2, 3, 4]
METHODS_TWIN = ["random", "wachter", "dice_random", "mint_style", "cac", "cac_d", "cac_r"]  # repo ids; keep this order
METHOD_LABEL = {"random": "Random", "wachter": "Wachter", "dice_random": "DiCE-random",
                "mint_style": "MINT-style", "cac": "CAC", "cac_d": "CAC-D", "cac_r": "CAC-R",
                "prob": "Prob.", "cacr_expert": "CAC-R (expert graph)", "prob_disc": "Prob. (discovered graphs)"}
EQ_AUDIT_SEED_BASE = None   # set to a base that cannot collide with ENSEMBLE_SEEDS (e.g. 7_000_000); record why in REPO_MAP

@dataclass
class World:
    dataset: str; seed: int; kind: str        # kind in {"original", "stress"}
    tau: float
    method_scm: object                         # expert-graph M fitted on generated training rows (method side)
    true_scm: object                           # hidden truth
    p_plus: Callable                           # black box: record(s) -> probability of favourable class
    true_outcome_proba: Optional[Callable]     # twin outcome model g(record) if saved/reconstructible, else None

def load_world(dataset: str, seed: int, kind: str) -> World: ...
def applicant_record(world: World, applicant_id) -> object: ...   # the applicant's original record x
def load_promised_plans(dataset: str, seed: int, kind: str) -> pd.DataFrame:
    """One row per PROMISED plan (the calibration pool of Tables 11–12):
    columns method, applicant_id, rank (1 = first promised), action (repo's action object),
    true_success (bool, the field Table 12 uses), own_R (bool, method-side R), audit_K (int, of 20)."""
def build_search_ensemble(world: World) -> list: ...    # exactly the 10 pre-registered search members (discovered graphs)
def build_audit_ensemble(world: World) -> list: ...     # exactly the 20 pre-registered audit members (nested order kept)
def build_ensemble(world: World, M: int, seed_base: int, graph_mode: str) -> list:
    """Generic builder. graph_mode='expert' = bootstrap equations on the expert graph only (Prob.-style);
    'discovered' = expert graph + edges found on each bootstrap sample (CAC-R-style)."""
def replay(scm, x, action) -> object: ...               # abduct x's noise under scm, apply action, recompute descendants
def replay_true(world: World, applicant_id, action) -> object: ...   # replay through truth with the stored true noise
def approve(world: World, record) -> bool: ...          # p_plus(record) >= tau
def load_applicant_outcomes(dataset: str, seed: int, kind: str) -> pd.DataFrame:
    """Per applicant and method (twin): method, applicant_id, U_true (bool), first (bool). Include 'prob' if saved."""
def real_plans(dataset: str, seed: int = 42) -> pd.DataFrame:
    """Real data, every PROPOSED plan: method, applicant_id, rank, R, A, cost, usable (R and A),
    and the A components as bools: ok_immutable, ok_direction, ok_nchanges, ok_budget."""
def expert_graph(dataset: str) -> list[tuple[str, str]]: ...   # (parent, child) with the paper's feature names
def action_rules(dataset: str) -> pd.DataFrame: ...            # feature, actionable, direction, cost_weight, kind
ENFORCEMENT = {}   # method -> short text read from the code: how each rule is applied, e.g.
                   # "hard filter" / "penalty in objective" / "not enforced during search". Fill by reading baseline code.
def fmt_p(p: float) -> str: ...     # reuse PFORMAT_FN so p-values look like the paper's
```

If the repo has batched (vectorised) replay, use it inside `replay` and add `replay_many(scm, x, actions)`. B1 uses it when it exists.

### 0.4 Acceptance for Step 0 (run once, about 5 minutes)

Write `analysis/gapfix/check_adapter.py`. It should:
- take 200 random promised plans from Adult world 0 (fixed RNG seed 0);
- recompute own R with `replay(world.method_scm, …)`, and audit K with `build_audit_ensemble`;
- assert both match the saved `own_R` and `audit_K` for 100% of plans.

If they don't match, fix the adapter (usually the member order or the abduction convention). Don't continue until they match.

Commit: `GF-0: repo map and adapter`.

### 0.5 Shared helpers: create `analysis/gapfix/common.py` exactly as below

```python
"""Shared helpers for gap-fix analyses (no repo internals here)."""
import re
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import beta
from sklearn.metrics import roc_auc_score

OUT_DIR = Path("artifacts/gapfix")      # change only if ARTIFACT_DIR says otherwise
GEN_DIR = Path("paper/generated")       # set from REPO_MAP GEN_DIR
OUT_DIR.mkdir(parents=True, exist_ok=True); GEN_DIR.mkdir(parents=True, exist_ok=True)
BOOT_B = 2000                            # applicant-cluster bootstrap resamples for new intervals
BOOT_SEED = 20261216

def cp_lower(K, M, alpha=0.05):
    """One-sided Clopper-Pearson lower bound Beta^{-1}(alpha; K, M-K+1); 0 when K = 0."""
    K = np.asarray(K, float); out = np.zeros_like(K)
    pos = K > 0
    out[pos] = beta.ppf(alpha, K[pos], M - K[pos] + 1)
    return out

def auc(y, s, w=None):
    y = np.asarray(y, bool); s = np.asarray(s, float)
    if w is not None:
        m = np.asarray(w) > 0; y, s, w = y[m], s[m], np.asarray(w)[m]
    if y.all() or (~y).all():
        return float("nan")
    return float(roc_auc_score(y, s, sample_weight=w))

def brier(y, p, w=None):
    return float(np.average((np.asarray(p, float) - np.asarray(y, float)) ** 2, weights=w))

def calib_share(K, y, bound):
    """Group plans by K; share of plans in groups whose true rate >= the group's bound."""
    df = pd.DataFrame({"K": K, "y": np.asarray(y, float), "b": bound})
    g = df.groupby("K").agg(n=("y", "size"), rate=("y", "mean"), b=("b", "mean"))
    return float(g.loc[g.rate >= g.b - 1e-12, "n"].sum() / g.n.sum())

def cluster_boot(df, stat_fns, strata_cols=("dataset", "world"), cluster_col="applicant_id",
                 B=BOOT_B, seed=BOOT_SEED):
    """Applicant-cluster bootstrap within strata (as in Section IV-D). stat_fns: name -> f(df, w) -> float.
    Returns {name: (lo, hi)} 95% percentile intervals; every statistic uses the same resamples."""
    rng = np.random.default_rng(seed)
    strat_key = df[list(strata_cols)].astype(str).agg("|".join, axis=1).to_numpy()
    clus_key = strat_key + "|" + df[cluster_col].astype(str).to_numpy()
    cl, uniq = pd.factorize(clus_key)                       # cluster code per plan
    strat_of_cl = pd.Series(strat_key).groupby(cl).first().sort_index().to_numpy()
    groups = [np.flatnonzero(strat_of_cl == s) for s in np.unique(strat_of_cl)]
    n_cl = len(uniq)
    vals = {k: [] for k in stat_fns}
    for _ in range(B):
        cnt = np.zeros(n_cl)
        for g in groups:
            np.add.at(cnt, g[rng.integers(0, len(g), len(g))], 1)
        w = cnt[cl]
        for k, f in stat_fns.items():
            vals[k].append(f(df, w))
    out = {}
    for k, v in vals.items():
        v = np.asarray(v, float); v = v[~np.isnan(v)]
        out[k] = tuple(np.percentile(v, [2.5, 97.5])) if len(v) else (float("nan"), float("nan"))
    return out

_MACRO = re.compile(r"^GF[A-Za-z]+$")
def write_macros(d, name):
    """Write \\newcommand lines to GEN_DIR/gapfix_<name>.tex. Names must be GF + letters only."""
    lines = ["% Generated by analysis/gapfix; do not edit by hand."]
    for k, v in sorted(d.items()):
        assert _MACRO.match(k), f"bad macro name {k}"
        lines.append(f"\\newcommand{{\\{k}}}{{{v}}}")
    (GEN_DIR / f"gapfix_{name}.tex").write_text("\n".join(lines) + "\n")

def pct(x):  return f"{100 * x:.1f}"
def f3(x):   return "--" if x != x else f"{x:.3f}"
def ci3(lo, hi): return f"[{lo:.3f}, {hi:.3f}]"
```

Add `tests/test_gapfix_common.py`:
- `cp_lower(20, 20) ≈ 0.05**(1/20)` (to 1e-9), and `cp_lower(0, 20) == 0`;
- `auc` returns NaN for a single class;
- `calib_share` on a toy frame gives the hand-computed value;
- `cluster_boot` with B = 50 returns intervals that contain the full-sample AUC on a toy dataset;
- `write_macros` rejects `GF1x`.

Add once to the paper preamble (after the existing generated-number inputs):

```latex
\IfFileExists{generated/gapfix_existing.tex}{\input{generated/gapfix_existing.tex}}{}
\IfFileExists{generated/gapfix_text.tex}{\input{generated/gapfix_text.tex}}{}
\IfFileExists{generated/gapfix_cert.tex}{\input{generated/gapfix_cert.tex}}{}
\IfFileExists{generated/gapfix_more.tex}{\input{generated/gapfix_more.tex}}{}
\IfFileExists{generated/gapfix_runs.tex}{\input{generated/gapfix_runs.tex}}{}
```

Use the path relative to the main .tex that matches GEN_DIR. Make `NUMBERS_CMD` also run `python -m analysis.gapfix.tables` and `python -m analysis.gapfix.existing_numbers` after its current steps, so `make v2-paper` regenerates everything.

### 0.6 Macros for numbers that already exist: `analysis/gapfix/existing_numbers.py`

Several text fixes quote existing results. Generate them from saved artifacts; never type them.

```python
from analysis.gapfix import adapter as A
from analysis.gapfix.common import write_macros, pct, cp_lower
import pandas as pd

def twin_utrue(dataset, method, kind="original"):
    frames = [A.load_applicant_outcomes(dataset, s, kind) for s in A.WORLD_SEEDS]
    d = pd.concat(frames); return d.loc[d.method == method, "U_true"].mean()

m = {
    "GFTwinCacHeloc": pct(twin_utrue("heloc", "cac")),          # Table 7: 96.0
    "GFTwinWachterHeloc": pct(twin_utrue("heloc", "wachter")),  # Table 7: 19.0
    "GFMaxBoundBonf": f"{cp_lower([20], 20, alpha=0.01)[0]:.3f}",   # k=5 plans, alpha/5 = 0.01
}
write_macros(m, "existing")
```

Acceptance: `GFTwinCacHeloc` and `GFTwinWachterHeloc` equal the Table 7 cells (96.0 and 19.0). If they don't, the adapter's outcome loader is wrong; fix it before continuing.

Commit: `GF-0b: shared helpers and existing-number macros`.

---

## 4. Batch A: text fixes (cheapest first; one commit each)

Format of each item:
- **Where:** where to look.
- **Anchor:** text to find, quoted from the PDF.
- **Do:** the edit, with the new LaTeX.
- **Check:** a grep that must pass afterwards.

`\SCM`, `TABn`, `K7` and so on are the placeholders from Step 0.

### A1. GF-O1: say the real-data headline is graded by CAC's own model (high)

Four edits.

(a) **Abstract.**
- Anchor: `whereas CAC reaches 100.0% usability` (if the abstract was replaced earlier, the anchor is `whereas our evolutionary search CAC reaches 100.0%`).
- Do: insert `, graded by the \SCM{} it searched with,` right after `CAC`, keeping the existing macro or number for 100.0. Example result: `whereas CAC, graded by the \SCM{} it searched with, reaches 100.0\% usability`. Change nothing else in the abstract.

(b) **Fig. 3 caption.**
- Anchor: `only the causal methods serve everyone.`
- Do: replace it with:
```latex
only the causal methods serve everyone, as graded by the estimated \SCM{} they searched with; Section~V-D tests this against a hidden truth.
```

(c) **V-A.**
- Anchor: `The two causal methods, MINT-style and CAC, cover 100.0% and 100.0% under the shared M.`
- Do: add right after that sentence:
```latex
These two rates are graded by the same estimated \SCM{} that both methods searched with, and the point-based proposals are replayed through it too, so this comparison favours methods that plan with that \SCM{}. Section~V-D removes the advantage: under a hidden true \SCM{}, CAC serves \GFTwinCacHeloc\% of HELOC applicants and Wachter \GFTwinWachterHeloc\% (Table~\ref{TAB7}).
```

(d) **Conclusion.**
- Anchor: `whereas CAC serves all applicants across all 10 seed trials.`
- Do: replace it with:
```latex
whereas CAC serves all applicants across all 10 seed trials when graded by the \SCM{} it searched with, and \GFTwinCacHeloc\% of HELOC applicants under a hidden true \SCM{}.
```

Use the source's style for "Section~V-D" (SECTION_REF_STYLE).

Check: `grep -c "GFTwinCacHeloc" <tex files>` returns 2; the PDF shows 96.0 in both places.

### A2. GF-C1: appendix with the expert graphs and action rules (high)

Write `analysis/gapfix/graph_appendix.py`. It writes `GEN_DIR/gapfix_graphs.tex` with two tables per dataset (Adult, German, HELOC, Diabetes): the edges, grouped by child, and the action rules.

```python
from analysis.gapfix import adapter as A
from analysis.gapfix.common import GEN_DIR
import collections

def esc(s): return str(s).replace("_", r"\_").replace("&", r"\&").replace("%", r"\%")
out = []
for ds, label in [("adult", "Adult"), ("german", "German"), ("heloc", "HELOC"), ("diabetes", "Diabetes")]:
    par = collections.defaultdict(list)
    for p, c in A.expert_graph(ds): par[c].append(p)
    out += [r"\begin{table}[!t]", rf"\caption{{Expert causal graph for {label}: each feature with its parents.}}",
            rf"\label{{tab:gf-graph-{ds}}}", r"\centering\footnotesize", r"\begin{tabular}{ll}", r"\hline",
            r"Feature & Parents\\", r"\hline"]
    out += [rf"{esc(c)} & {esc(', '.join(sorted(ps)))}\\" for c, ps in sorted(par.items())]
    out += [r"\hline", r"\end{tabular}", r"\end{table}", ""]
    rules = A.action_rules(ds)
    out += [r"\begin{table}[!t]", rf"\caption{{Action rules for {label}: changeable features, allowed direction and cost weight $w_j$.}}",
            rf"\label{{tab:gf-rules-{ds}}}", r"\centering\footnotesize", r"\begin{tabular}{lllc}", r"\hline",
            r"Feature & Type & Direction & $w_j$\\", r"\hline"]
    for _, r in rules[rules.actionable].iterrows():
        out.append(rf"{esc(r.feature)} & {esc(r.kind)} & {esc(r.direction)} & {r.cost_weight:g}\\")
    out += [r"\hline", r"\end{tabular}", r"\end{table}", ""]
(GEN_DIR / "gapfix_graphs.tex").write_text("\n".join(out))
```

Notes:
- Copy the table rule style of the existing tables if they use `\toprule` and similar instead of `\hline`.
- If `cost_weight` doesn't exist, drop that column.
- Use the feature names exactly as the paper's tables print them. Add a name map in the adapter if the code names differ.

Add a new appendix after Appendix A:
```latex
\section{Expert graphs and action rules}\label{app:graphs}
Every method uses the expert graphs and action rules below; the twin worlds perturb these graphs as described in Section~IV-C. Edge counts match Table~\ref{TAB15}.
% Source sentence from DECISION H2, e.g.:
% The Adult and German graphs are adapted from~\cite{KEY}; the HELOC and Diabetes graphs were drawn by the authors from domain knowledge.
\input{generated/gapfix_graphs.tex}
```

Then:
- Write the source sentence from H2 (see H2's fallback if it is blank).
- In IV-A, after the dataset list, add: `The expert graphs and action rules for every dataset are listed in Appendix~\ref{app:graphs}.`

Check: the edge count per dataset equals what the Table 15 generator counts as "Edges" (printed values Adult 25, German 37, HELOC 28, Diabetes 17), and the number of actionable features equals "Actions" (7, 11, 8, 3). If Table 15 counts edges into the outcome node and `expert_graph` doesn't (or the other way round), make the appendix match Table 15's definition and say so in the caption. If they still differ, stop and report.

### A3. GF-R1: say how the certificate differs from [7]'s lower-confidence-bound rule (medium-high)

(a) **II-B.**
- Anchor: `was studied by Karimi et al. [7].` (the sentence starting `Recourse with unknown equations, based on a probabilistic model of equations over a fixed graph structure`).
- Do: add right after it:
```latex
Their method already accepts a plan only if its expected validity minus a multiple of its standard deviation under the posterior clears the decision threshold, a lower-confidence-bound rule; this bound is computed on the same posterior used to search and carries no stated coverage. Our certificate differs in being an exact binomial bound with stated coverage, computed on models held out from the search, for the plans of any method.
```

(b) **Table 1, row "Karimi et al. (probabilistic) [7]".**
- Do: change the "Uncertainty in the causal model" cell from `Equations` to `Equations (LCB on validity)`.
- If A32 renamed the column, it is the "Uncertainty handled" column.

Fact basis, for the human only: [7], Eqs. (8)–(9), constraint E[h] ≥ 0.5 + γ_LCB·√Var[h], with γ_LCB = 2 and 2.5 in its experiments. Don't cite equation numbers in the paper.

Check: `grep -n "lower-confidence-bound rule"` matches once.

### A4. GF-S1: rename "Coverage" and fix the "Proposition 2 allows" sentence (high)

(a) **Table 21 generator** (TABLE_GENERATORS).
- Do: change the column header `Coverage` to `Calib.\ share`.
- Caption anchor: `Coverage: share of plans whose agreement group has a true success rate at least its Clopper–Pearson bound.`
- Do: replace the caption sentence with:
```latex
Calib.\ share: share of plans in agreement groups (plans with the same $K$) whose true success rate is at least the group's Clopper--Pearson bound. This is group-level calibration against the hidden truth, not the per-plan coverage of Proposition~2, which concerns $Q$.
```

(b) **End of V-K.**
- Anchor: `which is the gap between the ensemble and the truth that Proposition 2 allows.`
- Do: replace the whole sentence that ends there. The sentence starts `The bound is not uniformly conservative`; keep that opening, its "85.9%" and "82.1%" macros and the Adult clause unchanged, and replace only the final clause from `, which is the gap` with:
```latex
. This shortfall lies outside Proposition~2, which says nothing about the true \SCM{} unless it is a draw from $Q$; it measures how far the Adult twin worlds depart from the ensemble.
```

(c) Run `grep -n -i "coverage" <tex files>` and update any other mention of Table 21's column the same way. Keep "coverage" where it means the Clopper–Pearson property in III-G and Proposition 2.

Check: no "Coverage" header in Table 21; III-G still says "coverage at least 1 − α".

### A5. GF-O2: conclusion claim about the bound (medium-high)

- Anchor: `attaches a certificate whose ensemble-relative bound also held against the hidden truth in our twin worlds.`
- Do: replace it with:
```latex
attaches a certificate whose ensemble-relative bound was conservative for every pooled agreement group in our twin worlds, though not for all groups on Adult (Table~\ref{TAB21}).
```

### A6. GF-O3: "outperforms every causal alternative" (medium)

- Anchor: `outperforms every causal alternative when causal structure matters`
- Do: replace it with:
```latex
outperforms every single-model causal method when causal structure matters, and the equation-only ensemble of Prob.\ on HELOC
```
- If C1 runs and D6's result says something stronger, D6 may update this clause; otherwise leave it.

### A7. GF-O4: CAC-R's real-data certificates are expected (medium)

- Anchor (V-H): `CAC-R on those real applicants boosts that share to 93.8%.`
- Do: add right after it:
```latex
Because CAC-R searches over draws from the same procedure that produces the audit ensemble, this rise is expected and is not independent evidence of real success; the twin worlds provide that test.
```

### A8. GF-O5: state what the pre-registration timestamp rests on (medium-low)

Run these:

```bash
git log --diff-filter=A --format='%h %ad' --date=short -- <prereg file 1> <prereg file 2>
git log --reverse --format='%h %ad' --date=short -- <ARTIFACT_DIR> | head -1     # first committed result
git branch -r --contains <prereg commit hash> | head -3
```

- **Variant A**, if the pre-registration commit is older than the first committed result and is on a remote branch.
  - Write `\newcommand{\GFPreregCommit}{<short hash>}` and `\newcommand{\GFPreregDate}{<date>}` into `gapfix_existing.tex` from `existing_numbers.py` (read with `subprocess`, never typed).
  - In IV's first paragraph, after `are verified again when generating the paper's numbers)`, add:
    ```latex
    Both documents were committed to the public repository before the first run (commit \texttt{\GFPreregCommit}, \GFPreregDate).
    ```
- **Variant B**, otherwise or if unsure. Add in the same place:
  ```latex
  The pre-registration is internal: the documents, their hashes and the full commit history are in the code release, but they were not deposited with an external registry.
  ```
  Also add `% TODO(human): confirm Variant B, or give the date the pre-registration was first pushed`.
- Never deposit the documents anywhere now.

### A9. GF-O6: smaller overstatements (low)

- V-G: `Three additional checks confirm the twin-world findings.` → `Three additional checks are consistent with the twin-world findings.`
- V-E: `The benefit of CAC-R thus does not hinge on how the original truth was built` → `The benefit of CAC-R thus does not appear to hinge on how the original truth was built`
- Title: change only if DECISION H3 says so.

### A10. GF-N7: ceiling on three real datasets (medium)

In VI-C (Threats to validity), add at the end:
```latex
On Adult, German and Diabetes most methods serve nearly every applicant on real data (Table~\ref{TAB3}), so the real-data benchmark separates methods mainly on HELOC; this ceiling is why the twin and stress worlds carry the main evidence.
```

### A11. GF-N8: what Q is conditioned on (low-medium)

- Anchor (III-G): the paragraph that starts `The second condition is demanding`.
- Do: add at its end:
```latex
Here $Q$ is the distribution of the ensemble procedure given the training data, and the independence of the audit members holds conditionally on that data; Proposition~2 says nothing about variation across training samples.
```

### A12. GF-N9 and GF-S4: how to use the bound, and selection among plans (medium)

(a) **III-G.**
- Anchor: `with probability at least 1 − α (Proposition 2).`
- Do: add right after it:
```latex
The bound applies to a plan fixed before the audit ensemble is consulted.
```

(b) **VI-A.**
- Anchor: the last sentence of the section, `while its certificate informs the user how far away the plan sits.`
- Do: add after it:
```latex
In use, the certificate can be shown with the recommended plan, or used to abstain when it falls below a chosen threshold. If a plan is instead chosen among $k$ candidates because of its certificate, the audit ensemble has taken part in the choice, and the chosen plan's bound should be computed at level $\alpha/k$; for $k=5$ and $M'=20$ the largest such bound is \GFMaxBoundBonf. A larger audit ensemble raises the largest attainable bound (Table~\ref{TAB21}).
```

(c) **Table 16 caption** (generator).
- Do: append `Shares take the best of an applicant's up to five plans, so they describe the plans, not a bound for a chosen plan (Section~III-G).`

### A13. GF-S6: one data split (low)

In VI-C, add:
```latex
Search seeds vary only the search; the data split, the black box and the fitted \SCM{} are fixed, so the spread across seeds understates variability across data samples. The twin worlds, which regenerate the data, partly address this.
```

### A14. GF-S7: conformal wording (low)

- Anchor (II-C): `Unlike conformal prediction [30], it does not rely on exchangeability with a calibration set; it is an exact binomial bound over sampled models,`
- Do: replace it with:
```latex
Like conformal prediction~\cite{K30}, it relies on exchangeable draws, but of structural causal models from the ensemble distribution rather than of data points, and it gives an exact binomial bound for each plan,
```
- Keep the rest of the sentence (`closest in spirit to the sampling-based guarantees of Section II-D.`).

### A15. GF-C3: [7]'s impossibility result (medium)

In VI-A, insert before the text added in A12(b):
```latex
Karimi et al.~\cite{K7} show that recourse cannot be guaranteed without the true structural equations. CAC-R does not escape this: it replaces a guarantee with an ensemble-relative certificate whose agreement with a hidden truth is measured in the twin worlds. Their subpopulation-based recourse, which avoids abducting an individual's noise, is a complementary route that we do not study.
```

### A16. GF-C2: state the categorical counterfactual assumption (medium)

Read the twin-world generator to see how a generated row's categorical noise is stored, and the abduction code for categorical nodes:

```bash
grep -rn "categor" --include=*.py <twin code> | head
```

- Anchor (III-B step 1): `middle quantile of the observed category under the fitted P(Xj | paj).`
- Do: append one of these sentences, choosing the one that matches the code:
  - If the twin worlds store a uniform position inside the category's probability interval:
    ```latex
    This assumes a monotone inverse-CDF mechanism for categorical nodes, whose counterfactuals are not identified from data. The twin worlds store each applicant's true position within the category's interval, so the midpoint used by every method is an approximation that the twin evaluation penalises.
    ```
  - If the twin worlds also generate categorical values from the midpoint, or store no categorical noise:
    ```latex
    This assumes a monotone inverse-CDF mechanism for categorical nodes, whose counterfactuals are not identified from data; the twin worlds generate categorical values in the same way, so this choice does not by itself favour or penalise any method.
    ```
  - Anything else: write a one-sentence factual description of what the code does, plus `% TODO(human): check wording`.

### A17. GF-C5: name the tests behind Table 15 (low-medium)

Find the code that writes Table 15 (`grep -rn "Supported\|CI upheld" --include=*.py .`). Read which orientation method and conditional-independence test it uses, the significance level, and whether results are corrected for multiple tests. Then change the Table 15 caption to:

```latex
``Supported'': edges whose direction is supported by <ORIENTATION METHOD, as named in the code> at level <ALPHA>. ``CI upheld'': <CI TEST NAME> tests at level <ALPHA> that are not rejected<, Holm-corrected | , without multiple-testing correction>.
```

Use only names the code itself makes explicit (function or library names, for example `fisherz` or `kci` from a library already in requirements). If the method isn't clear, keep the current caption and add `% TODO(human): name the orientation and CI tests for Table 15`.

### A18. GF-C6: edge test naming; mild confounder (low)

- III-F: `missing edges supported by a partial-dependence test` → `missing edges supported by a partial $F$-test`.
- VI-B item 1: append:
```latex
Edge discovery in CAC-R uses a linear partial $F$-test, so it misses edges that act only through non-linear effects, and the hidden confounder of the stress worlds enters only as correlated noise of two features, a mild form of confounding.
```

### A19. GF-X3: how the objective weights were chosen (low-medium)

Run `grep -n "0.6\|0.3\|0.2\|lambda\|λ\|margin" <prereg files>`.
- If the weights `(1, 0.6, 0.3, 0.2)`, the margin `0.05` and the 12 grid points all appear in a pre-registration document: after `The weight coefficients are (λv, λc, λf, λp) = (1, 0.6, 0.3, 0.2).` add
  ```latex
  These weights, the margin and the grid size were fixed in the pre-registration and were not tuned.
  ```
- Otherwise add `% TODO(human): say how the CAC weights and margin were chosen (for example, set by hand before the main runs, never tuned on test applicants)` and list it in the report. Don't write a claim you can't verify.

### A20. GF-X4: CAC-R and the real-data benchmark (low)

At the start of V-H, add:
```latex
CAC-R is not part of the pre-registered real-data benchmark: it was designed for the question the twin worlds answer, since real data have no truth that could show its benefit.
```

Then check `ARTIFACT_DIR` for CAC-R real-data plans on Adult.
- If they exist: add the Adult CAC-R row to the Table 16 generator.
- If they don't: append to that sentence ` It was run on the real German and HELOC applicants only.`

### A21. GF-X5: code archive and HELOC access (low)

In "Data and code availability", add:
```latex
The HELOC data are distributed by FICO under its own terms~\cite{K59}; the repository contains the code that prepares them.
```

Then:
- Check whether a HELOC data file is committed in the repo (`git ls-files | grep -i heloc | head`). If one is, add `% TODO(human): check FICO's terms allow redistributing the HELOC file in the repository` and list it in the report.
- Add `% TODO(human): archive the tagged release (e.g. Zenodo) and add its DOI here`. Don't add any visible placeholder text.

### A22. GF-N4: re-implemented baselines and ROAR (medium)

VI-B item 5: append:
```latex
No official code is available for ROAR~\cite{K25} or PROBE~\cite{K26}; our PROBE-style baseline is a re-implementation, and a ROAR-style baseline was not run.
```

### A23. GF-P3: contradictory Prob. sentence (low)

- IV-B item 6: `An ensemble of M Ms, trained on that graph by means of bootstrapping, represents their Gaussian-process posterior.`
- Replace it with: `An ensemble of $M$ \SCM s, trained on that graph by bootstrapping, stands in for the Gaussian-process posterior of~\cite{K7}.` (Keep the source's plural form for "Ms".)

### A24. GF-P4: one norm in Proposition 1 and the fidelity check (low)

First run `grep -rn "fidelity\|state_gap\|l1" --include=*.py <analysis code> | head` to check whether any reported number computes an L1 "state-fidelity gap".
- **If none does** (the usual case):
  - In Proposition 1, replace `the range-scaled L1 norm` with
    ```latex
    the range-scaled $L_\infty$ norm $\|v\| = \max_j |v_j|/s_j$
    ```
  - This matches F in (6). The proof is unchanged.
- **If one does:** keep L1, and in the sentence after the proof replace `(∥x̃ − z∥ is the state-fidelity gap)` with `(a range-scaled L1 counterpart of the state-fidelity gap)`.

### A25. GF-#5: two wrong cross-references (low)

- V-B: `Section IV-C breaks exactly this tie.` → `Section V-D breaks exactly this tie.`
- V-K: `consistent with Section IV-C: where acting on features without descendants is enough` → change `Section IV-C` to `Section V-D`.
- Use SECTION_REF_STYLE for both.

### A26. GF-#6: notation clashes (low)

- **Proposition 2.**
  - Anchor: `θ(a) = PrM′∼Q [a works in M′]`.
  - Do: use a tilde model, `\theta(a)=\Pr_{\tilde{\SCM}\sim Q}[a \text{ works in } \tilde{\SCM}]`, and make the same change in the proof and anywhere else the random model is written M′. $M'$ stays the audit size.
- **III-B.**
  - Anchor: `M = (S, PU)`.
  - Do: use `\SCM = (\mathcal{F}, P_U)`, and wherever the structural equations are called S nearby, call them $\mathcal{F}$.
  - Keep S for the action's feature set.

### A27. GF-#7: "MINT" shorthand (low)

At the end of IV-B item 5 (`not the original solver.`), add: `We write MINT for this baseline in the text.`

### A28. GF-#8: Athey sentence (low)

- Anchor (II-C): `Simulation designs where synthetic data generated using a generative model are fit to real data, like the Wasserstein GAN strategy of Athey et al. [31] for causal effect estimators, are employed to provide a ground truth for recourse.`
- Do: replace it with:
```latex
Simulation designs that fit a generative model to real data, such as the Wasserstein GAN approach of Athey et al.~\cite{K31} for causal effect estimators, provide a known ground truth; we apply the same idea to recourse.
```

### A29. GF-#9: leftover PROBE sentence (low)

Delete `If PROBE-style plans lose usability after replay, robustness to implementation noise is not a substitute for robustness to causal-model error.` from V-K.

### A30. GF-#10: duplicate Carrizosa sentence (low)

Delete from II-C only: `Carrizosa and Navas-Orozco [52], [53] create robust counterfactuals with statistical guarantees,`. Repair the punctuation of the surrounding sentence. Keep the II-D sentence.

### A31. GF-#11: reference details (low)

Edit these `.bib` entries; add only these fields, exactly as written:
- Upadhyay et al., NeurIPS 2021 ([25]): `pages = {16926--16937}`
- Jiang et al., Artif. Intell. 336 ([28]): `doi = {10.1016/j.artint.2024.104218}`
- König et al., AAAI 2023 ([47]): `volume = {37}, number = {10}, pages = {11847--11855}, doi = {10.1609/aaai.v37i10.26398}`
- De Toni et al., FAccT 2025 ([50]): `pages = {89--107}`

### A32. GF-#12: Table 1 column name (low)

Rename the column `Uncertainty in the causal model` to `Uncertainty handled`.

### A33. GF-#13: V-J script list (low)

- Anchor: `(two more for the exploratory analyses of Sections V-E and V-K)`.
- Do: replace it with `(further scripts for the exploratory analyses of Sections V-E, V-H and V-K and Appendix~B)`.
- Also check which script produces V-H; if it isn't one of those, name it in the repo's README.

### A34. GF-#16: DOI header line (low)

Replace `Digital Object Identifier Not assigned; manuscript under review` with the template's default `\doi{...}` line as it appears in the IEEE Access template's own sample file in the repo (`grep -rn "\\\\doi{" <template dir>`). If the sample file isn't in the repo, use `\doi{10.1109/ACCESS.2017.DOI}` and add `% TODO(human): confirm against the current IEEE Access template`.

### A35. GF-A2: three sentences for grammar and tone (low)

- V-I: `CAC-R decisively defeats MINT` → `CAC-R clearly outperforms MINT-style`
- VII: `Proposal validity is a bad proxy` → `Proposal validity is a poor proxy`
- II-C: `The process of recourse may lose its validity when the classifier itself is changed.` → `Recourse may become invalid when the classifier changes.`

### A36. GF-#3: trim the origins paragraph (medium; only if H1 is answered)

In Section II's first paragraph, remove every citation whose key isn't in H1's KEEP list. Then:
- Delete any sentence left with no citation.
- Merge sentences so the paragraph still reads as one paragraph.
- Remove each dropped key from the .bib only if it isn't cited anywhere else (`grep -rn "<key>" <tex files>`).
- Rebuild and check that reference numbering is in order of first citation and no `?` appears.

### A37. GF-P1, P2, #14: figure readability (low-medium)

Change the plotting code (PLOT_FILES).

**Fig. 4(a).** Give each method its own Okabe–Ito colour, and hatch the point-based methods so the figure also works in grey:

```python
STYLE = {"Random": ("#E69F00", ""), "Wachter": ("#56B4E9", "//"), "DiCE-random": ("#009E73", ".."),
         "MINT-style": ("#999999", ""), "CAC": ("#0072B2", ""), "CAC-D": ("#CC79A7", "\\\\"),
         "CAC-R": ("#D55E00", "")}
# bar(..., color=STYLE[m][0], hatch=STYLE[m][1], edgecolor="black", linewidth=0.4)
```

**Fig. 4(b).** Change the legend label `Clopper--Pearson bound` to `Clopper–Pearson bound`, using a Unicode en dash in the Python string.

**Fig. 5 and Fig. 4.** Draw the figure at its final size so nothing is scaled down:
- `figsize=(7.16, 2.4)` for a double-column figure, `(3.5, 2.4)` for a single column;
- `plt.rcParams.update({"font.size": 8, "axes.labelsize": 8, "legend.fontsize": 7, "xtick.labelsize": 7, "ytick.labelsize": 7})`;
- include the figure with `width=\textwidth` or `\columnwidth` accordingly.

Check: regenerate the figures with NUMBERS_CMD; data points must be identical (same arrays), only styling changes.

After Batch A, build the PDF and run TEST_CMD and HASH_CHECK_CMD. Commit `GF-A: batch A done`.

---

## 5. Batch B: analyses on saved runs (no new search; one replay pass)

Everything in Batch B reads saved artifacts. Only B1 replays plans through models; B2 to B9 are pandas on saved files. Two scripts:
- `analysis/gapfix/replay_scores.py` (B1): one replay pass, saved per world, resumable.
- `analysis/gapfix/tables.py` (B2 to B9): reads B1's output and the saved run artifacts, writes every new table to `GEN_DIR/gapfix_tab_<name>.tex`, every new number to macro files, and every result-dependent flag to `artifacts/gapfix/summary.json` (Batch D reads it).

Macro files: B2 to B5 go to `gapfix_cert.tex`; B6 to B9 go to `gapfix_more.tex`; C1 writes `gapfix_runs.tex`; C2 writes `gapfix_timing.tex`. `write_macros` overwrites its file, so `tables.py` collects two dicts, `CERT = {}` and `MORE = {}`, adds every macro below to the right one with `CERT.update(...)` / `MORE.update(...)`, and calls `write_macros(CERT, "cert")` and `write_macros(MORE, "more")` once, at the very end.

Put this at the top of `tables.py`, right after the imports (`import json, numpy as np, pandas as pd`, `from scipy.stats import wilcoxon`, `from analysis.gapfix import adapter as A`, `from analysis.gapfix.common import *`), and use `MNAME` for every macro name that carries a method:
```python
MNAME = {"random": "Random", "wachter": "Wachter", "dice_random": "Dice", "mint_style": "Mint", "cac": "Cac",
         "cac_d": "CacD", "cac_r": "CacR", "prob": "Prob", "cacr_expert": "CacRE", "prob_disc": "ProbD"}
DSNAME = {"adult": "Adult", "german": "German", "heloc": "Heloc", "diabetes": "Diabetes"}
SUMMARY = OUT_DIR / "summary.json"
def flag(**kw):
    import json
    d = json.loads(SUMMARY.read_text()) if SUMMARY.exists() else {}
    d.update(kw); SUMMARY.write_text(json.dumps(d, indent=1))
def tex_table(path_name, caption, label, header, rows, colspec, star=False, note=None):
    env = "table*" if star else "table"
    out = [rf"\begin{{{env}}}[!t]", rf"\caption{{{caption}}}", rf"\label{{{label}}}", r"\centering\footnotesize",
           rf"\begin{{tabular}}{{{colspec}}}", r"\hline", " & ".join(header) + r"\\", r"\hline"]
    out += [" & ".join(map(str, r)) + r"\\" for r in rows]
    out += [r"\hline", r"\end{tabular}"]
    if note: out.append(rf"\par\smallskip\parbox{{0.95\linewidth}}{{\footnotesize {note}}}")
    out.append(rf"\end{{{env}}}")
    (GEN_DIR / f"gapfix_tab_{path_name}.tex").write_text("\n".join(out) + "\n")
```
Match the existing tables' rule style (`\toprule` etc.) if the paper uses it. Every new caption ends with `Exploratory, not pre-registered.`

All new tables except `tab:gf-comp` (B2) and `tab:gf-ablation` (C1) go into a new appendix, placed after the expert-graph appendix:
```latex
\section{Additional analyses}\label{app:extra}
The analyses in this appendix were added after the pre-registered runs; they reuse the saved plans and do not change any pre-registered result.
\IfFileExists{generated/gapfix_tab_method.tex}{\input{generated/gapfix_tab_method.tex}}{}
\IfFileExists{generated/gapfix_tab_searchaudit.tex}{\input{generated/gapfix_tab_searchaudit.tex}}{}
\IfFileExists{generated/gapfix_tab_worlds.tex}{\input{generated/gapfix_tab_worlds.tex}}{}
\IfFileExists{generated/gapfix_tab_outcome.tex}{\input{generated/gapfix_tab_outcome.tex}}{}
\IfFileExists{generated/gapfix_tab_afail.tex}{\input{generated/gapfix_tab_afail.tex}}{}
\IfFileExists{generated/gapfix_tab_cost.tex}{\input{generated/gapfix_tab_cost.tex}}{}
\IfFileExists{generated/gapfix_tab_timing.tex}{\input{generated/gapfix_tab_timing.tex}}{}
```
(The appendix is the "Appendix B" of rule 10; if the paper's appendices are lettered differently, use the next free letter.)

### B1. One replay pass over all promised plans (N1, N2, S2, C4)

Write `analysis/gapfix/replay_scores.py`:

```python
"""Replay every promised plan of the ORIGINAL twin worlds once through: the method-side SCM,
the 10 search members, the 20 audit members and 20 expert-graph-only members. Resumable per world."""
import argparse, time
import numpy as np, pandas as pd
from analysis.gapfix import adapter as A
from analysis.gapfix.common import OUT_DIR

def eq_seed_base(ds, seed):
    # 20 members per world; spacing 100 keeps worlds apart and away from the repo's own seeds
    return A.EQ_AUDIT_SEED_BASE + 1000 * A.DATASETS_TWIN.index(ds) + 100 * seed

def score_world(ds, seed, kind="original"):
    out = OUT_DIR / f"plan_scores_{ds}_{kind}_{seed}.parquet"
    if out.exists():
        return pd.read_parquet(out)
    t0 = time.time()
    w = A.load_world(ds, seed, kind)
    plans = A.load_promised_plans(ds, seed, kind)
    search = A.build_search_ensemble(w)
    audit = A.build_audit_ensemble(w)
    eq = A.build_ensemble(w, 20, eq_seed_base(ds, seed), "expert")
    rows = []
    for r in plans.itertuples(index=False):
        x = A.applicant_record(w, r.applicant_id)
        p_own = float(w.p_plus(A.replay(w.method_scm, x, r.action)))
        ok = lambda ens: [bool(A.approve(w, A.replay(m, x, r.action))) for m in ens]
        aud = ok(audit)
        y_b = y_a = np.nan
        if w.true_outcome_proba is not None:
            y_b = float(w.true_outcome_proba(x))
            y_a = float(w.true_outcome_proba(A.replay_true(w, r.applicant_id, r.action)))
        rows.append(dict(dataset=ds, world=seed, method=r.method, applicant_id=r.applicant_id, rank=int(r.rank),
                         y=bool(r.true_success), own_R=bool(r.own_R), audit_K_saved=int(r.audit_K),
                         margin=p_own - w.tau, own_R_re=p_own >= w.tau,
                         K_search=sum(ok(search)), K_audit=sum(aud), K_audit10=sum(aud[:10]),
                         K_eq=sum(ok(eq)), out_before=y_b, out_after=y_a))
    df = pd.DataFrame(rows)
    bad_R = (df.own_R_re != df.own_R).mean(); bad_K = (df.K_audit != df.audit_K_saved).mean()
    assert bad_R == 0 and bad_K == 0, f"{ds} w{seed}: own_R mismatch {bad_R:.4f}, audit_K mismatch {bad_K:.4f}"
    df.to_parquet(out)
    print(f"{ds} world {seed}: {len(df)} plans in {time.time() - t0:.0f}s", flush=True)
    return df

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--only", default=None, help="e.g. adult:0")
    a = ap.parse_args()
    todo = [(d, s) for d in A.DATASETS_TWIN for s in A.WORLD_SEEDS]
    if a.only:
        d, s = a.only.split(":"); todo = [(d, int(s))]
    for d, s in todo:
        score_world(d, s)
    df = pd.concat(pd.read_parquet(OUT_DIR / f"plan_scores_{d}_original_{s}.parquet") for d, s in todo)
    df.to_parquet(OUT_DIR / "plan_scores.parquet")
    print("total plans", len(df))
```

Notes:
- If the repo has batched replay, use `A.replay_many` inside `ok` (same results, much faster).
- `margin` uses the method-side \SCM{} and the black box, so it is the "own margin" score.
- Run `python -m analysis.gapfix.replay_scores --only adult:0` first. Multiply its time by 15 for the full estimate. If the full pass would take more than 6 hours, drop `K_eq` (set it to NaN and skip the `eq` ensemble) and note it in the report; B2 then leaves out the expert-graph row.
- Then run the full pass in the background: `nohup python -m analysis.gapfix.replay_scores > artifacts/gapfix/replay.log 2>&1 &` and check with `tail -3`.

Acceptance:
- The asserts pass for every world (own R and audit K reproduce the saved values for 100% of plans).
- `len(plan_scores) == 27608`, the size of the calibration pool in Table 11. If not, `load_promised_plans` is filtering differently from the Table 11 generator; fix the adapter.

Commit `GF-B1: replay pass`.

### B2. Certificate vs stronger comparators, with intervals (N1, S3) → `tab:gf-comp`, main text

In `tables.py`:

```python
import numpy as np, pandas as pd
from analysis.gapfix import adapter as A
from analysis.gapfix.common import *

df = pd.read_parquet(OUT_DIR / "plan_scores.parquet").reset_index(drop=True)
# leave-one-world-out base rate of the plan's method within its dataset
tot = df.groupby(["dataset", "method"]).y.agg(["sum", "count"])
wtot = df.groupby(["dataset", "method", "world"]).y.agg(["sum", "count"])
k = pd.MultiIndex.from_frame(df[["dataset", "method"]]); kw = pd.MultiIndex.from_frame(df[["dataset", "method", "world"]])
df["base"] = (tot["sum"].reindex(k).to_numpy() - wtot["sum"].reindex(kw).to_numpy()) / \
             (tot["count"].reindex(k).to_numpy() - wtot["count"].reindex(kw).to_numpy())
df["base"] = df["base"].fillna(df.y.mean())   # a method seen in one world only has no out-of-world rate

SCORES = {  # name: (column or function, is_probability, label in table)
    "audit":  (df.K_audit / 20,  True,  r"Audit certificate ($K/M'$, $M'=20$)"),
    "single": (df.own_R.astype(float), True, r"Single-\SCM{} replay ($R$)"),
    "margin": (df.margin, False, r"Own margin $p^{+}-\tau$"),
    "search": (df.K_search / 10, True, r"Search-ensemble agreement ($M=10$)"),
    "eq":     (df.K_eq / 20, True, r"Expert-graph-only ensemble ($M=20$)"),
    "base":   (df.base, True, r"Method$\times$dataset base rate"),
}
if df.K_eq.isna().all(): SCORES.pop("eq")
y = df.y.to_numpy()
masks = {"pooled": np.ones(len(df), bool), **{d: (df.dataset == d).to_numpy() for d in A.DATASETS_TWIN}}
S = {n: np.asarray(v[0], float) for n, v in SCORES.items()}

full = {(n, g): auc(y[m], S[n][m]) for n in S for g, m in masks.items()}
best = max((n for n in S if n != "audit"), key=lambda n: full[(n, "pooled")])

fns = {}
for n in S:
    for g, m in masks.items():
        fns[f"{n}|{g}"] = (lambda n, m: lambda d, w: auc(y[m], S[n][m], w[m]))(n, m)
fns["diff_best"] = lambda d, w: auc(y, S["audit"], w) - auc(y, S[best], w)
fns["diff_single"] = lambda d, w: auc(y, S["audit"], w) - auc(y, S["single"], w)
ci = cluster_boot(df, fns)
```

Table (two-column float, `table*`, placed in V-F right after Table 12's float):
- Columns: `Score & Adult & German & HELOC & Pooled AUC [95\% CI] & Brier`.
- One row per score in the order of `SCORES`. Cells: `f3(full[(n, d)])` per dataset; pooled cell `f"{f3(full[(n,'pooled')])} {ci3(*ci[n+'|pooled'])}"`; Brier `f3(brier(y, S[n]))` when `is_probability`, else `--`.
- Caption: `Discrimination of true success among the 27{,}608 promised plans of the original twin worlds by scores available before deployment. Intervals: applicant-cluster bootstrap within dataset and world ($B=\GFBootB$). The base rate is computed leaving out the plan's own world. Exploratory, not pre-registered.` (the count 27{,}608 is the pool size already printed in the paper; if the paper has a macro for it, use the macro.)
- Label `tab:gf-comp`. File `gapfix_tab_comp.tex`. Insert `\IfFileExists{generated/gapfix_tab_comp.tex}{\input{generated/gapfix_tab_comp.tex}}{}` in V-F after Table 12's float.

Macros (add to `CERT`):
```python
SCORE_TEXT = {"single": "single-model replay", "margin": "the own-model margin", "search": "search-ensemble agreement",
              "eq": "an expert-graph-only ensemble", "base": "the method-by-dataset base rate"}
CERT.update({"GFBootB": str(BOOT_B),
     "GFAucAuditPooled": f3(full[("audit", "pooled")]), "GFAucAuditLo": f3(ci["audit|pooled"][0]), "GFAucAuditHi": f3(ci["audit|pooled"][1]),
     "GFAucSinglePooled": f3(full[("single", "pooled")]), "GFAucSingleLo": f3(ci["single|pooled"][0]), "GFAucSingleHi": f3(ci["single|pooled"][1]),
     "GFAucBestPooled": f3(full[(best, "pooled")]), "GFBestCompName": SCORE_TEXT[best],
     "GFAucDiffBest": f3(full[("audit", "pooled")] - full[(best, "pooled")]),
     "GFAucDiffBestLo": f3(ci["diff_best"][0]), "GFAucDiffBestHi": f3(ci["diff_best"][1]),
     "GFAucDiffSingle": f3(full[("audit", "pooled")] - full[("single", "pooled")]),
     "GFAucDiffSingleLo": f3(ci["diff_single"][0]), "GFAucDiffSingleHi": f3(ci["diff_single"][1])})
```

Flags: `flag(clear_win=bool(ci["diff_best"][0] > 0), best_comp=best)`.

Acceptance:
- `GFAucAuditPooled` and `GFAucSinglePooled` equal the paper's existing values (0.932 and 0.572) to three decimals. If they differ, find how the existing H6 code computes AUC (`grep -rn "roc_auc\|auc" --include=*.py <analysis code>`) and use the same score and the same plan set. Don't change the existing numbers.
- Every pooled CI contains its point estimate.

Commit `GF-B2: certificate vs comparators`.

### B3. AUC per method (S2) → `tab:gf-method`, appendix

For each method in `A.METHODS_TWIN` order (skip methods with no promised plans):
- columns: `Method & Plans & True rate (\%) & AUC audit [95\% CI] & AUC single & AUC margin`;
- `Plans` = count; `True rate` = `pct(y.mean())`;
- AUCs as in B2 on that method's rows, the CI from one extra `cluster_boot` call that holds one function per method (`f"m|{method}"`);
- if the smaller class (true successes or failures) has fewer than 20 plans, write `--` in all three AUC cells and add `$^\dagger$` to the method name; the note says `$^\dagger$ fewer than 20 plans in one outcome class.`

Caption: `Discrimination of true success within each method's promised plans (original twin worlds). Pooled AUC also reflects differences between methods; this table removes them. Exploratory, not pre-registered.` Label `tab:gf-method`.

Macros: `GFMethodAuditBeatsSingle` = the count of methods (with AUCs shown) where AUC audit > AUC single, and `GFMethodShown` = the number of methods with AUCs shown. Both plain integers.

Commit `GF-B3: AUC per method`.

### B4. Search-ensemble bound vs held-out audit bound (N2, S4) → `tab:gf-searchaudit`, appendix

Rows from CAC-R's plans only (`df.method == "cac_r"`):

| Row | K | M | bound |
|---|---|---|---|
| Search ensemble (selected the plan) | `K_search` | 10 | `cp_lower(K_search, 10)` |
| Audit, first 10 members | `K_audit10` | 10 | `cp_lower(K_audit10, 10)` |
| Audit, all 20 members | `K_audit` | 20 | `cp_lower(K_audit, 20)` |

Columns: `Ensemble & Mean agreement (\%) & True rate (\%) & Optimism (pts) [95\% CI] & Mean bound & Calibrated share (\%) & Full agreement: plans / true (\%) / bound`.
- Mean agreement = `pct((K/M).mean())`; True rate = `pct(y.mean())` (same in every row).
- Optimism = mean agreement − true rate, in percentage points, `f"{100*v:.1f}"`; CI from `cluster_boot`.
- Mean bound = `f3(bound.mean())`. Calibrated share = `pct(calib_share(K, y, bound))`.
- Full agreement: plans with K = M; their count, their true rate and the bound at K = M (0.741 for M = 10, 0.861 for M = 20, from `cp_lower`, never typed).

Also compute `diff = optimism(search) − optimism(audit first 10)` with its CI in the same `cluster_boot` call.

Macros: `GFOptSearch`, `GFOptAuditTen`, `GFOptAudit`, `GFOptDiff`, `GFOptDiffLo`, `GFOptDiffHi`, `GFCalibSearch`, `GFCalibAuditTen`.
Flag: `flag(bias_shown=bool(lo_diff > 0))`.

Caption: `CAC-R's promised plans in the original twin worlds, scored by the ensemble that selected them and by the held-out audit ensemble. Optimism: mean agreement minus true success rate. Exploratory, not pre-registered.` Label `tab:gf-searchaudit`.

Commit `GF-B4: search vs audit bound`.

### B5. Clustered intervals for Table 11 (N5)

Table 11's Wilson intervals treat plans as independent, but plans of one applicant are correlated.
- Open the Table 11 generator (TABLE_GENERATORS). Reuse its own grouping of plans into rows (by K, or by its bins). Import the grouping function or copy its bin edges exactly.
- In `tables.py`, for each Table 11 row compute the true rate's 95% interval with `cluster_boot` (one function per row: weighted mean of `y` within the row). Save `artifacts/gapfix/table11_cluster_ci.json` as `{row_key: [lo, hi]}`.
- In the Table 11 generator, add a last column `Cluster 95\% CI` that reads that file when it exists (format `[0.xxx, 0.xxx]` or percentages, matching the Wilson column). Leave every existing column and cell unchanged.
- Append to Table 11's caption: `The last column resamples applicants within dataset and world ($B=\GFBootB$) and is exploratory, not pre-registered.`

Acceptance: existing cells byte-identical (diff the generated .tex before and after, ignoring the new column); each cluster interval contains its row's rate and is at least as wide as the Wilson interval for most rows (report how many rows are narrower, if any).

Commit `GF-B5: clustered CIs in Table 11`.

### B6. Spread across worlds (S5) → `tab:gf-worlds`, appendix

From `A.load_applicant_outcomes(ds, seed, kind)` for kind in original and stress (if stress worlds use other seeds, add `STRESS_SEEDS` to the adapter and use them):
- per (kind, dataset, world, method): `U_true` mean and `first` mean;
- methods: MINT-style, CAC, CAC-D, Prob., CAC-R (skip any not saved);
- cell = `f"{pct(min)}--{pct(max)}"` over the worlds of that dataset.

Layout (`table*`): two panels in one tabular, `U true (\%)` then `First (\%)`, each with columns `Method & Adult & German & HELOC` for the original worlds and the same three for the stress worlds (7 columns; use `\multicolumn{3}{c}{Original}` and `\multicolumn{3}{c}{Stress}` header cells).

Macros:
- `GFWorldsCacrGeCac`: `"a of b"`, where b = number of (dataset, world) pairs in the original worlds and a = pairs where CAC-R's U true ≥ CAC's.
- `GFWorldsCacrGeCacStress`: the same for the stress worlds.

Acceptance: the mean over worlds of each method's U true equals its Table 7 / stress-table value (weighted by applicants, which are 60 per world, so the plain mean). If not, the outcome loader is wrong.

Caption: `Range (minimum--maximum) over the five worlds of each dataset. Exploratory, not pre-registered.` Label `tab:gf-worlds`.

Commit `GF-B6: world spread`.

### B7. Change in the true outcome (C4) → `tab:gf-outcome`, appendix

Only if `plan_scores.out_before` is not all NaN (the twin worlds have a true outcome model). Otherwise `flag(outcome_available=False)`, write no table, and go to B8.

For each method, take its first promised plan per (dataset, world, applicant) (`rank == 1`):
- `delta = out_after − out_before` (probability of the favourable true outcome);
- columns: `Method & Plans & Mean change (pts) [95\% CI] & Share with change $>0$ (\%) & True success (\%)`;
- mean change = `f"{100*delta.mean():.1f}"`, CI from `cluster_boot`.

Macros: `GFOutDelta<MNAME>` for every method and `GFOutPos<MNAME>` (share > 0). Flag: `flag(outcome_available=True, outcome_cacr_positive=bool(lo_cacr > 0))` where `lo_cacr` is the lower CI of CAC-R's mean change.

Caption: `Change in the hidden truth's probability of the favourable outcome after each method's first promised plan, replayed through the true \SCM{} (original twin worlds). Exploratory, not pre-registered.` Label `tab:gf-outcome`.

Commit `GF-B7: true outcome change`.

### B8. Why baselines fail the action rules (X1) → `tab:gf-afail`, appendix

First fill `ENFORCEMENT` in the adapter by reading each baseline's code (5 to 10 words each, factual, e.g. `immutables masked; direction and budget not enforced`). Then:
- use the same real-data rows and seeds that the Table 3 generator uses for its A column (find them in the generator);
- per method: plans, `A pass (\%)`, and for each rule the share of plans that fail it: `Immutable`, `Direction`, `$>3$ changes`, `Budget` (a plan can fail several), plus `Enforced as` from `ENFORCEMENT`;
- one table per dataset is too long: show HELOC in full, and for Adult, German and Diabetes only methods with A pass below 100%, in the same table with a dataset column.

Acceptance: the A pass rate per method and dataset equals Table 3's A column.

Macro `GFAfailList`: generated text, e.g. `Wachter (mostly direction) and DiCE-random (mostly the change limit)`, listing each method with A pass below 100% on HELOC and its most frequent failed rule, joined with commas and "and". Rule names: `immutable features`, `direction`, `the change limit`, `the budget`.

Caption: `Plans failing each action rule on real data. A plan can fail more than one rule. Exploratory, not pre-registered.` Label `tab:gf-afail`.

Commit `GF-B8: action-rule failures`.

### B9. Cost on applicants both methods serve (X2) → `tab:gf-cost`, appendix

Table 3's mean cost averages over different sets of served applicants. For each dataset and each baseline b:
- applicants that both CAC and b serve (have a usable plan), with the same seeds as Table 3;
- per applicant, cost as the Table 3 generator defines it (reuse its function);
- columns: `Dataset & Method & Common applicants & Cost of method & Cost of CAC`, with costs `f"{v:.3f}"`, plus a Wilcoxon signed-rank p from `scipy.stats.wilcoxon` formatted with `A.fmt_p`.

Macro `GFCostNote`: generated text, either `CAC remains the cheapest on the applicants both methods serve` (if CAC's cost ≤ b's for every b with at least 30 common applicants) or `the cost ranking changes for <methods> once applicants are matched`.

Caption: `Mean cost on applicants served by both CAC and the named method. Exploratory, not pre-registered.` Label `tab:gf-cost`.

After B9: run `python -m analysis.gapfix.tables`, build, check every new table appears in the PDF with no `??`, run TEST_CMD and HASH_CHECK_CMD. Commit `GF-B: batch B done`.

---

## 6. Batch C: new runs

Rule 5 still holds: new runs write to `artifacts/gapfix/runs/`, never over existing artifacts.

### C1. CAC-R with the expert graph only (N3) → `tab:gf-ablation`, main text

Goal: separate the effect of discovered edges (graph) from the effect of evolutionary search, with everything else fixed. Today the paper compares CAC-R (discovered edges + evolutionary search) with Prob. (expert graph + cost-ordered search), so two things change at once.

1. **Builder.** Give ENSEMBLE_BUILDER a parameter `graph_mode` with default `"discovered"` (today's behaviour) and option `"expert"` (skip edge discovery; bootstrap the equations on the expert graph only). Change nothing else in it.
2. **Method.** Register a method `cacr_expert` next to CAC-R in the twin runner: the same search, seeds, M = 10, δ = 0.1, the same audit ensemble, only `graph_mode="expert"` for the search ensemble.
3. **Regression check.** Run CAC-R with the default on Adult world 0, first 5 applicants, into `artifacts/gapfix/runs/check/`. Its plans must equal the saved CAC-R plans for those applicants exactly. If not, stop and fix (usually RNG order).
4. **Time estimate.** Time `cacr_expert` on those 5 applicants. Full run = per-applicant time × 1,800 (3 datasets × 5 worlds × 60 applicants × original and stress).
   - Under 48 hours: run original and stress worlds.
   - Over 48 hours: run original worlds only and say so in the caption.
5. **Optional Prob.-D** (DECISION H4): Prob. with `graph_mode="discovered"`, which completes the 2×2 design. Run it only if H4 allows and the C1 estimate is under 12 hours.
6. **Run** in the background, one process per dataset if the machine has the cores, resumable per world, logs in `artifacts/gapfix/runs/*.log`. Check with `tail -3`. Do Batches A and B meanwhile.
7. **Evaluate** with TWIN_EVAL_FN, the same function that makes Table 7 and the stress table, to get U true and First per applicant.
8. **Tests.** McNemar with Holm correction (MCNEMAR_FN, HOLM_FN), on paired applicants pooled over datasets and worlds, separately for original and stress worlds, on U true and on First:
   - graph effect: CAC-R vs CAC-R (expert graph);
   - search effect: CAC-R (expert graph) vs Prob.;
   - if Prob.-D ran: Prob.-D vs Prob. (graph effect under cost-ordered search) and CAC-R vs Prob.-D (search effect with discovered graphs).
   Holm over all tests in this table.

Table (`tab:gf-ablation`, single column, in V-E right after the existing CAC-R vs Prob. comparison):
- Upper part, columns `Method & Graph & Search & Orig. U true & Orig. First & Stress U true & Stress First` (percent, `pct`), rows Prob. (expert, cost-ordered), Prob.-D (if run), CAC-R expert graph (expert, evolutionary), CAC-R (discovered, evolutionary).
- Lower part, one row per test: `Comparison & Metric & Worlds & $\Delta$ (pts) & $p$ (Holm)`.
- Caption: `Ablation separating the graph from the search. Same seeds, ensemble size and audit as CAC-R. Exploratory, not pre-registered.`

Macros, written with `write_macros(..., "runs")` from `analysis/gapfix/ablation.py`: `GFAblU<MNAME>` and `GFAblFirst<MNAME>` (original worlds), `GFAblUStress<MNAME>`, and for the two main tests `GFAblGraphDelta`, `GFAblGraphP`, `GFAblSearchDelta`, `GFAblSearchP` (U true, original, Holm p via `A.fmt_p`).

Flags: `flag(c1_run=True, graph_sig=..., graph_dir="+"|"-", search_sig=..., search_dir=...)`, where `_sig` means Holm p < 0.05 for U true in the original worlds and `_dir` is the sign of CAC-R minus the comparison.

Acceptance: Prob.'s and CAC-R's rows equal their existing Table 7 / stress values (same saved outcomes).

Commit `GF-C1: expert-graph ablation`.

If H4 says no to C1, or the run fails and can't be fixed in one attempt: `flag(c1_run=False)`, no table, and D6 uses its fallback.

### C2. Runtime and hardware (N6) → `tab:gf-timing`, appendix

Run this when no other job is running (after C1 finishes), so the times are clean.

Write `analysis/gapfix/gapfix_timing.py`:
- HELOC real data, seed 42, the first 50 applicants of the test set used in Table 3;
- methods CAC, CAC-R, MINT-style (and Wachter as a cheap reference), with their normal configuration;
- per applicant, `time.perf_counter()` around the method's call that returns plans, single process, one thread if the repo has a thread setting (set `OMP_NUM_THREADS=1` etc. only if the paper's runs used one thread; otherwise leave the defaults and record them);
- hardware string from `platform.platform()`, the `Model name` line of `lscpu`, `os.cpu_count()`, and total RAM from `/proc/meminfo` (rounded to GB).

Table columns: `Method & Median s/applicant & Mean s/applicant & Max`. Caption: `Wall-clock time per applicant on HELOC (seed 42, first \GFTimingN{} applicants) on \GFHardware. Exploratory, not pre-registered.` Label `tab:gf-timing`.

Macros, written with `write_macros(..., "timing")`: `GFSecCac`, `GFSecCacR`, `GFSecMint` (median seconds, `f"{v:.1f}"`), `GFTimingN`, `GFHardware` (escape `_`, `%`, `&`, `#`). Add `\IfFileExists{generated/gapfix_timing.tex}{\input{generated/gapfix_timing.tex}}{}` to the preamble next to the other gapfix inputs. Flag `flag(c2_run=True)` (copy the `flag` function from `tables.py`; importing `tables.py` would rerun it).

Commit `GF-C2: timing`.

---

## 7. Batch D: put the results into the text

Read `artifacts/gapfix/summary.json` and pick each variant by its flags. Every number is a macro. One commit per item, `GF-D<n>: ...`.

### D1. Certificate vs comparators (N1, S2, S3)

(a) **V-F, the sentence that reports H6's AUC (0.932 vs 0.572).** Find it by grepping the macro or number. Append:
```latex
(95\% intervals [\GFAucAuditLo, \GFAucAuditHi] and [\GFAucSingleLo, \GFAucSingleHi]; difference \GFAucDiffSingle{} [\GFAucDiffSingleLo, \GFAucDiffSingleHi], applicant-cluster bootstrap)
```
before its full stop.

(b) **V-F, new paragraph right after that paragraph.**
- If `clear_win`:
```latex
Single-model replay is a weak comparator, so Table~\ref{tab:gf-comp} adds scores that also exist before deployment. The audit certificate still ranks plans best: its pooled AUC exceeds that of the strongest alternative, \GFBestCompName{} (\GFAucBestPooled), by \GFAucDiffBest{} [\GFAucDiffBestLo, \GFAucDiffBestHi]. Within methods, which removes differences between methods from the pooled AUC, the audit score beats single-model replay for \GFMethodAuditBeatsSingle{} of \GFMethodShown{} methods (Table~\ref{tab:gf-method}).
```
- Else:
```latex
Single-model replay is a weak comparator, so Table~\ref{tab:gf-comp} adds scores that also exist before deployment. Against the strongest of them, \GFBestCompName{} (AUC \GFAucBestPooled), the audit certificate's advantage is \GFAucDiffBest{} [\GFAucDiffBestLo, \GFAucDiffBestHi], so its ranking is not clearly better; what the audit ensemble adds is a finite-sample bound for each plan, which none of these scores provides. Within methods, the audit score beats single-model replay for \GFMethodAuditBeatsSingle{} of \GFMethodShown{} methods (Table~\ref{tab:gf-method}).
```

(c) **Abstract, only if `clear_win`.** In the clause that reports AUC 0.932 against 0.572, add after the single-model comparison: ` and simpler ensemble scores (AUC up to \GFAucBestPooled)`. Change nothing else. If not `clear_win`, leave the abstract alone.

### D2. Selection effect (N2, S4)

V-F, after D1's paragraph:
- If `bias_shown`:
```latex
Scoring a plan with the ensemble that selected it would be optimistic. For CAC-R's plans, search-ensemble agreement exceeds the true success rate by \GFOptSearch{} points, against \GFOptAuditTen{} points for ten held-out audit members (difference \GFOptDiff{} [\GFOptDiffLo, \GFOptDiffHi]; Table~\ref{tab:gf-searchaudit}). This is why the certificate uses a separate audit ensemble.
```
- Else:
```latex
For CAC-R's plans, agreement of the search ensemble that selected them overstates the true success rate by \GFOptSearch{} points and agreement of ten held-out audit members by \GFOptAuditTen{} points; the difference, \GFOptDiff{} [\GFOptDiffLo, \GFOptDiffHi], is not clearly positive (Table~\ref{tab:gf-searchaudit}). The separate audit ensemble is still needed, because Proposition~2 requires members that played no part in choosing the plan.
```

### D3. World spread (S5)

V-D, after the paragraph that reports Table 7's CAC-R vs CAC comparison:
```latex
The ranking is not an artefact of a few worlds: CAC-R's U~true is at least CAC's in \GFWorldsCacrGeCac{} original and \GFWorldsCacrGeCacStress{} stress dataset-worlds; Table~\ref{tab:gf-worlds} gives the range over worlds for every method.
```
If `GFWorldsCacrGeCac` is less than half of the pairs, replace the first clause with `The world-to-world spread is large:` and keep the rest.

### D4. True outcome (C4)

- If `outcome_available` and `outcome_cacr_positive`, in V-D after D3:
```latex
CAC-R's first promised plans also raise the hidden truth's probability of the favourable outcome, by \GFOutDeltaCacR{} points on average (Table~\ref{tab:gf-outcome}), so its recourse changes the outcome model, not only the black box's decision.
```
- If `outcome_available` and not positive: same place,
```latex
Approval by the black box does not imply a better true outcome: CAC-R's first promised plans change the hidden truth's probability of the favourable outcome by \GFOutDeltaCacR{} points on average (Table~\ref{tab:gf-outcome}).
```
- If not `outcome_available`: in VI-C,
```latex
The twin worlds grade a plan by the black box's decision under the true \SCM{}, not by a change in the true outcome; recourse that improves the outcome itself~\cite{KKonig} is not measured here.
```
  where `KKonig` is the existing .bib key whose DOI is `10.1609/aaai.v37i10.26398` (König et al., improvement-focused causal recourse). If that key isn't in the .bib, drop the citation.

### D5. Action rules and cost (X1, X2)

(a) **IV-B.** Anchor: the sentence starting `All baselines apply`. Replace that sentence with:
```latex
All baselines receive the same action rules, but they enforce them differently, as their original designs do: Table~\ref{tab:gf-afail} lists how each one applies them and which rule its plans fail.
```
(b) **V-A**, after the sentence that discusses A failures on HELOC:
```latex
The failures come from \GFAfailList{} (Table~\ref{tab:gf-afail}).
```
If `GFAfailList` is empty (no method below 100%), skip (b).

(c) **Table 3 caption** (generator): append `Mean costs cover each method's own served applicants; on applicants that both methods serve, \GFCostNote{} (Table~\ref{tab:gf-cost}).`

### D6. Graph vs search (N3)

V-E. Anchor: the sentence containing `showing that much of the gain stems`.
- If `c1_run`: replace the whole sentence with
```latex
The ablation in Table~\ref{tab:gf-ablation} separates the two changes: <GRAPH CLAUSE>; <SEARCH CLAUSE>.
```
  - GRAPH CLAUSE: if `graph_sig` and `graph_dir == "+"`: `adding discovered edges raises U~true by \GFAblGraphDelta{} points ($p=\GFAblGraphP$)`; if `graph_sig` and `"-"`: `adding discovered edges lowers U~true by \GFAblGraphDelta{} points ($p=\GFAblGraphP$)`; else: `adding discovered edges changes U~true by \GFAblGraphDelta{} points, which is not significant ($p=\GFAblGraphP$)`.
  - SEARCH CLAUSE: the same three forms with `with the graph fixed, evolutionary search instead of cost-ordered search` and the `Search` macros.
  - Write the deltas as absolute values in the clause if the sign is carried by "raises/lowers" (make the macro `f"{abs(v):.1f}"`, keeping a separate signed value in `summary.json`).
- If not `c1_run`: replace `showing that much of the gain stems` with `which suggests that much of the gain stems`, and in VI-B add:
```latex
CAC-R and Prob. differ in both the graph and the search, so the comparison does not show which of the two drives the difference.
```

### D7. Runtime (N6)

V-A, at the end of its first paragraph (if `c2_run`):
```latex
On \GFHardware, CAC needs a median of \GFSecCac{}~s per HELOC applicant, CAC-R \GFSecCacR{}~s and MINT-style \GFSecMint{}~s (Table~\ref{tab:gf-timing}).
```

### D8. Code list (with A33)

In V-J, add the new scripts to the list: `analysis/gapfix/` (replay pass, comparator and per-method AUCs, search-vs-audit, world spread, outcome change, action-rule failures, matched costs, ablation and timing). If V-J states a test count as a literal, update it from the TEST_CMD output and say so in the report.

Commit `GF-D: batch D done`.

---

## 8. Build and final checks

1. Run NUMBERS_CMD (it now runs the gapfix scripts), then build the PDF.
2. `grep -n "??\|undefined\|Overfull" <build log> | head`: no undefined references; fix any overfull box over 10pt in new text.
3. `grep -rn "\\\\GF[A-Za-z]*" <tex files> | grep -o "\\\\GF[A-Za-z]*" | sort -u` and check that every macro used is defined in a `gapfix_*.tex` file (a missing one prints nothing in the PDF because of `\IfFileExists`, so check this by hand).
4. `grep -rn "TODO(human)" <tex files>`: collect them for the report.
5. Page count of the main text (before the references) is at most 20. If not, move `tab:gf-comp` and `tab:gf-ablation` to the additional-analyses appendix and point to them from the text.
6. TEST_CMD passes (including `tests/test_gapfix_common.py`). HASH_CHECK_CMD passes.
7. Every existing table and headline number is unchanged: `git diff <commit before GF-0> -- <GEN_DIR>` shows only added files, the new Table 11 column and new caption text. If an existing number changed, stop and report.
8. Read the PDF pages that changed once, for broken sentences.

Commit `GF-final: build and checks`.

## 9. Final checklist (agent ticks what it did; human items listed for the human)

Agent:
- [ ] Step 0: repo map, adapter, adapter check (100% match), helpers, existing-number macros
- [ ] A1 to A37 (A36 only if H1 answered)
- [ ] B1 replay pass (27,608 plans), B2 to B9 tables and macros
- [ ] C1 ablation (or fallback recorded), C2 timing
- [ ] D1 to D8, variants chosen from `summary.json`
- [ ] Build clean, ≤20 pages main text, tests and hash check pass, existing numbers unchanged

Human (the agent lists these in the report, doesn't do them):
- [ ] Decisions H1 to H4 if still blank
- [ ] Every `TODO(human)` in the LaTeX
- [ ] Code archive DOI (A21)
- [ ] Author photos and biographies for the IEEE Access template
- [ ] If resubmitting after an IEEE Access decision: the list of changes in reply to reviewers

## 10. Report format (the agent's last message)

```
GAP FIXES REPORT
Commits: <count>, first <hash> last <hash>
Done: <item IDs>   Skipped: <item IDs + one-line reason each>
Decisions used: H1 <..> H2 <..> H3 <..> H4 <..>
Variants chosen: D1 clear_win=<..> best=<..>; D2 bias_shown=<..>; D4 outcome=<..>; D6 c1_run=<..> graph_sig=<..> search_sig=<..>
Key new numbers (from macros): AUC audit <..> [..], best comparator <name> <..>, diff <..> [..];
  optimism search <..> vs audit10 <..>; CAC-R>=CAC worlds <..>/<..>; ablation graph Δ <..> p <..>, search Δ <..> p <..>;
  seconds/applicant CAC <..> CAC-R <..> MINT <..>
Run times: replay pass <..>, C1 <..>, C2 <..>
Pages (main text): <..>   Tests: <pass/fail>   Hash check: <pass/fail>   Existing numbers unchanged: <yes/no>
TODO(human): <list with file:line>
Problems: <anything that stopped or looked wrong>
```

## 11. Message to paste into Claude Code

```
Read cac-revision/CAC_gap_fixes_orchestration.md and carry it out from Section 0 to the end, in order. No internet. Where a DECISION block is blank, use its recommended option; stop only at STOP blocks or failed acceptance checks. Start C1's long run in the background right after Step 0. Commit after each item. Don't print whole files or logs. Finish with the report in Section 10.
```

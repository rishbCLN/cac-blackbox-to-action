# Revision orchestration file: "When Valid Counterfactuals Fail as Actions: Certified Causal Recourse Under Model Uncertainty"

Target journal: IEEE Access. Prepared 15 Dec 2026 from a full read of the 14-page draft (`main.pdf`) and a literature check of 2020 to 2026 work. Every citation and link in this file was opened and checked by the reviewer; anything not fully confirmed is marked **VERIFY**.

---

## 0. Read this first: rules for the agent doing the revision

You are revising the paper's LaTeX source and, where asked, its experiment code (repo named in the paper: `github.com/rishbCLN/cac-blackbox-to-action`; `make v2` reproduces the study and `make v2-paper` regenerates numbers and the PDF). The research is already done. Do not search for more papers and do not change the novelty positioning beyond what this file says.

1. **Never invent a citation.** Use only the entries in Section 6. If you think another paper is needed, write `% TODO(human): citation needed for ...` in the LaTeX and list it in your final report.
2. **Never type a result number by hand.** Every number in the paper comes from saved artifacts through the paper-generation script. New numbers come only from re-running code. If a number you need is not produced by a script, add it to the script.
3. **Do not touch the two pre-registration documents** or anything hashed by them. New analyses are labelled "exploratory, not pre-registered".
4. **Do not change existing headline results.** Only wording, positioning, references and added exploratory analyses change.
5. **Stop at each `DECISION` block** in Section 2 and use the recommended option unless the human has written a different choice next to it.
6. Work in the order of Section 4. Commit after each work item with a message naming the item, e.g. `W3: rewrite related work`.
7. After all edits: build the PDF, run the full test suite (the draft reports 396 tests, 1 skipped), and fill in the checklist in Section 8.
8. Keep the IEEE Access template, double column. Keep the paper under 20 pages (IEEE Access recommends this; appendices and supplementary material do not count).

---

## 1. Verdict

- **Credible and suitable for IEEE Access**, after repositioning. The methodology is sound and unusually rigorous (pre-registration with hashed protocol, all failures in the denominator, 10 seeds, Holm-corrected exact McNemar tests, honest reporting of two failed hypotheses, a reproducibility script, public code).
- **Not done before as a whole.** No published paper or preprint found combines (a) a bootstrap ensemble of SCMs with data-supported added edges, (b) a held-out audit ensemble giving a one-sided Clopper-Pearson bound per plan, and (c) semi-synthetic twin worlds fitted on real credit data with a hidden judging SCM.
- **Each piece has close precedents**, and the current draft cites few of them:
  - Recourse that holds with high probability over uncertain structural equations: Karimi et al., NeurIPS 2020 (already ref [7]).
  - Actions valid on all, or a 1 - epsilon weighted share, of a set of candidate causal graphs, checked against the generating SCM: Li, Sinnott, Kohandel, Karimi, arXiv Nov 2026 (missing; concurrent work).
  - Minimum-cost causal recourse is fragile; robust causal recourse: Dominguez-Olmedo, Karimi, Schoelkopf, ICML 2022 (missing).
  - Lower bound on the probability a counterfactual stays valid, from sampled (including bootstrap-retrained) models: Stepka, Stefanowski, Lango (BetaRCE), KDD 2025 (missing).
- **Most novel part:** the per-plan statistical certificate under causal-model uncertainty, computed on an ensemble kept apart from the search, applicable to any method's plans, with calibration checked against a hidden truth (AUC 0.932 vs 0.572).
- **Weakest parts as contributions:** the CAC evolutionary search (engineering vehicle) and Proposition 1 (follows from Lipschitz continuity; the draft already says "not deep").
- **Embarrassment risk: low** if Sections 4 and 5 are applied. Main risks today: missing 2022 to 2026 robustness literature, framing CAC-R as if ensemble-robust causal recourse were new, the word "Certified" implying more than Proposition 2 gives, visible traces of an earlier review cycle ("added after peer review").

---

## 2. Decisions for the human (agent: use the recommended option unless overridden)

### DECISION D1: What does the paper lead with?
- **Option A (recommended): lead with the certificate.** The headline contribution becomes "a per-plan statistical certificate of recourse validity under SCM uncertainty, computed on an audit ensemble independent of the search", with the twin worlds as the evidence that it works. Reason: Li et al. (Nov 2026), CARMA (FAccT 2024) and Plecko et al. (May 2026) already evaluate causal recourse against a known or semi-synthetic truth, so "ground-truth evaluation" alone is weaker; nobody found gives a held-out per-plan certificate for causal-model uncertainty.
- Option B: lead with the twin-world evaluation (circularity of self-graded causal recourse), with CAC-R and the certificate as the remedy.
- Human's choice: `____` (blank = Option A)

### DECISION D2: The word "Certified" in the title
- **Option A (recommended): keep "Certified" but define it** in the abstract and Section III-G as a statistical lower bound whose coverage holds relative to the ensemble's distribution of models (Proposition 2), and say plainly that it is not a guarantee about the real world. Least disruptive; matches repo naming.
- Option B: change the title to "When Valid Counterfactuals Fail as Actions: Causal Recourse With Statistical Validity Certificates Under Model Uncertainty".
- Option C: "... : Statistically Audited Causal Recourse Under Model Uncertainty".
- Human's choice: `____` (blank = Option A)

### DECISION D3: Pima Diabetes dataset
- **Option A (recommended): keep it in the real-data benchmark only, as now**, but move its rows to an appendix table and keep the "not medical advice" limitation. Reviewers may object to recourse on glucose and insulin.
- Option B: drop it entirely (changes the 1,129-applicant count and many tables; avoid unless the human insists).
- Human's choice: `____` (blank = Option A)

### DECISION D4: Which new experiments to run
- **Recommended: E1 (PROBE-style baseline) and E2 (ensemble size and delta sensitivity).** E3 (ROAR-style baseline) and E4 (reversed-edge twin worlds) if time allows.
- Human's choice: `____` (blank = E1 + E2)

---

## 3. Facts about the draft the agent needs

**Authors:** Rishabh Kumar, Shashwat Karn, Vicky Kumar Singh (VIT Vellore, B.Tech. students), Priyadharsini M (VIT Vellore, supervisor, corresponding author).

**Claimed contributions (Section I, three numbered items):**
1. C1: pre-registered benchmark with a same-plan measure: V (proposal validity), R (validity after causal replay), A (actionability rules), F (state fidelity), joint usability U = R AND A on the same plan as primary metric; 1,129 applicants, 4 datasets, 10 seeds, 6 methods.
2. C2: ground-truth evaluation "free of circularity": semi-synthetic twin worlds with a hidden true SCM (perturbed graph, equations fitted on real data, stored noise).
3. C3: CAC-R: accept a plan if it succeeds in at least 1 - delta of a bootstrap ensemble of plausible SCMs (M = 10, delta = 0.1) whose graphs add data-supported edges; audit ensemble of M' = 20 gives a one-sided Clopper-Pearson lower bound (alpha = 0.05; max bound 0.05^(1/20) = 0.861); Proposition 2.
- Also: CAC (evolutionary action search, population 60, 200 generations, margin 0.05, plausibility term), CAC-D control, Proposition 1 (validity gap).

**Headline numbers (do not change):** Wachter 48.8% proposal validity but 15.4% usability on HELOC; CAC 100.0% usability; MINT drops to 57.0% true usability on HELOC twins; CAC-R 98.7%, 100.0%, 100.0% true usability on Adult, German, HELOC twins; certificate AUC 0.932 vs 0.572 for single-SCM replay; Brier 0.076 vs 0.174; 99.1% true success among plans certified by all 20 audit members vs mean bound 86.1%.

**Section map of the draft:** I Introduction; II Related Work (A point-based and actionability, B causal recourse, C robustness, model shift and evaluation); III Proposed Method (A formulation, B SCMs and replay, C audit measures, D why valid proposals fail / Prop. 1, E CAC, F CAC-R, G certificate / Prop. 2); IV Protocol (A datasets, B methods, C twin worlds incl. stress worlds, D statistics); V Results (A real data, B seeds, C ablation, D twin worlds, E Prob. and stress worlds, F calibration, G sensitivity on real data, H certificates on real data, I hypotheses, J verification); VI Discussion (A meaning, B limitations, C threats); VII Conclusion; Data and code availability; References [1]-[34]; Biographies.

---

## 4. Work items, in order

Each item gives: where (section plus a quoted anchor so you can `grep` the .tex), what to do, and replacement text. Anchors are quoted from the PDF; LaTeX may differ in hyphenation or math markup, so search for a distinctive 3 to 5 word fragment.

### W1. Abstract

Anchor: `lose usability (MINT drops to 57.0% on HELOC). We introduce CAC-R, which accepts plans succeeding on most plausible Ms sampled by bootstrapping and attaches a Clopper–Pearson lower bound certificate from an independent ensemble.`

Replace with (keep the math macros the source uses for M):
> lose usability (a MINT-style cheapest-plan baseline drops to 57.0% on HELOC). We introduce CAC-R, which accepts plans succeeding on most plausible Ms sampled by bootstrapping, and attaches to every plan a certificate: a one-sided Clopper–Pearson lower bound on its success probability, computed on an audit ensemble never used in search. The bound holds relative to the ensemble's distribution of models, and we test empirically how well it tracks a hidden truth.

Do not change any number in the abstract.

### W2. Introduction: contributions and novelty statement

Anchor: `This paper presents three contributions.` through the end of item 3 (`... and evaluate the plans with a retrained black box.`).

If D1 = Option A, replace the three items with:

> This paper makes three contributions. Ensemble-based robustness of causal recourse to model uncertainty has been studied before [7], [DOMINGUEZ22], [LI26]; probabilistic validity guarantees for counterfactuals under classifier change have been studied as well [HAMMAN23], [MARZARI24], [STEPKA25]. To our knowledge, no prior work attaches to each recourse plan a statistical certificate of validity under uncertainty about the structural causal model itself, computed on models held out from the search, nor tests such certificates against hidden real-data-fitted SCMs.
> 1) **A per-plan certificate under causal-model uncertainty.** An audit ensemble of M' plausible SCMs, built independently of the search, yields a one-sided Clopper–Pearson lower bound on each plan's success probability (Proposition 2). The certificate applies to the plans of any method, causal or not. Paired with CAC-R, which accepts a plan only if it succeeds across at least a 1 − δ fraction of a bootstrap ensemble whose graphs add data-supported edges, it predicts true success far better than single-model replay.
> 2) **A twin-world evaluation against a hidden truth.** Semi-synthetic twins of three real credit and income datasets, with a perturbed true graph, equations fitted on real data and stored applicant noise, show how much of a causal method's self-graded success survives when the judge is not the model it searched with. Stress worlds change the edge selection, the equation family and add a latent confounder.
> 3) **A pre-registered same-plan benchmark.** Proposal validity (V), replay validity (R), actionability (A) and state fidelity (F) are kept apart, and an applicant counts as served only when one plan satisfies R and A together (U). The protocol was fixed and hashed before any run.

If D1 = Option B, use the same text but swap items 1 and 2.

Also in Section I, anchor `Causal recourse [6], [7] relies on a structural causal model (M). Still, this approach runs into a subtler problem.` Add after the paragraph that ends `A plan that works in the estimate can still fail in the real world.` one sentence:
> This risk was recognised early [7], and recent work makes causal recourse robust to it [DOMINGUEZ22], [LI26]; what is still missing is a way to tell, for a given plan, how far it can be trusted.

### W3. Related Work: rewrite Section II

Keep II-A as is, except add one sentence at the end of II-A:
> Benchmarks and libraries such as CARLA [CARLA21] and the survey of Guidotti [10] compare such methods on properties of the proposed point; reachable-set verification [KOTHARI24] instead asks whether any actionable recourse exists at all.

In II-B, anchor `All these approaches assume the given graph.` Replace that sentence with:
> These approaches assume the given graph is correct. Recourse that remains valid for nearby individuals or under bounded model error was studied by Dominguez-Olmedo et al. [DOMINGUEZ22] and Ehyaei et al. [EHYAEI23], and König et al. [KONIG23] ask that recourse improve the true outcome, not only the prediction. Concurrent work by Li et al. [LI26] enumerates the graphs of a Markov equivalence class, fits a structural model to each, and searches for actions valid in all of them or in a 1 − ε weighted share; it judges actions against the generating SCM but gives no per-plan certificate. Scalable amortised causal recourse is studied in CARMA [CARMA24], and a general formal treatment appears in [PLECKO26].

Then add a new subsection **II-D (or renumber so it follows II-C): PROBABILISTIC VALIDITY GUARANTEES**, using the paragraph in Section 5.2 of this file.

In II-C, anchor `Our certificate is a one-sided binomial bound [24] evaluated on an ensemble unseen by the search, in the spirit of conformal prediction [25].` Replace with:
> Our certificate is a one-sided binomial bound [24] evaluated on an ensemble of structural causal models unseen by the search. Unlike conformal prediction [25], it does not rely on exchangeability with a calibration set; it is an exact binomial bound over sampled models, closest in spirit to the sampling-based guarantees of Section II-D.

Also in II-C, after `Bui et al. [18] and Marzari et al. [19] make recourse robust to future model changes,` add `Upadhyay et al. [UPADHYAY21] optimise recourse against worst-case model shifts, Pawelczyk et al. [PAWELCZYK23] bound the probability that noisy implementation invalidates a recourse, De Toni et al. [DETONI25] show that recourse can be invalidated over time, and Jiang et al. [JIANG24S] survey robust counterfactual explanations.`

Fit with the journal: cite at least one IEEE Access counterfactual paper in II-A, e.g. after the CARE sentence: `Genetic search for counterfactuals has also been used with embedded feature weights [ALJALAUD24], and counterfactuals with multiple desired properties have been studied for credit scoring [DASTILE24].`

### W4. Table 1

Add three rows above the "CAC / CAC-R (ours)" row. Columns: Method | Searches over | Causal replay | Action rules | Uncertainty in the causal model | Joint audit (R AND A) | Judged against.

| Method | Searches over | Causal replay | Action rules | Uncertainty in the causal model | Joint audit | Judged against |
|---|---|---|---|---|---|---|
| Dominguez-Olmedo et al. [DOMINGUEZ22] | Action a | Known SCM | Cost | Perturbations of the individual (robust recourse) | No | Same SCM |
| Li et al. [LI26] (concurrent) | Action a | GP-SCM per graph | Cost | Graph (equivalence class), worst-case or 1 − ε | Partial | Generating SCM (synthetic, semi-synthetic) |
| BetaRCE [STEPKA25] | Point z | None | – | Model retraining, Beta-posterior bound | No | Retrained models |

**VERIFY** the Dominguez-Olmedo "uncertainty" cell wording against the paper's abstract (https://proceedings.mlr.press/v162/dominguez-olmedo22a.html) before finalising.

Change the MINT row label to `MINT-style, after Karimi et al. [6]`.

### W5. Rename the "MINT" baseline everywhere

The baseline is cost-ordered grid enumeration with causal replay (Section IV-B item 5), not Karimi et al.'s original solver.
- In Section IV-B item 5, anchor `MINT [6]: identical cost-ordered enumeration`, replace the label with `MINT-style [6]` and add at the end of the item: `It follows the minimal-intervention formulation of [6] but is our grid-based re-implementation, not the original solver.`
- In text, tables and figure legends: replace `MINT` with `MINT-style` on first use in each section and in every table/figure caption. In table bodies and figure legends you may keep the short label `MINT*` with a caption note `*MINT-style re-implementation`. Do this in the plotting code, not by editing images.
- Abstract: handled in W1.

### W6. Remove traces of an earlier review cycle

IEEE Access uses single-anonymised review and does not use major/minor revision rounds; text saying something was "added after peer review" reads as a recycled submission. Replace exactly:

| Location | Current text | Replace with |
|---|---|---|
| IV-B item 6 (Prob.) | `It was added after peer review, is not pre-registered, and is assessed on the twin worlds only.` | `It was added after the pre-registered runs, is therefore exploratory, and is assessed on the twin worlds only.` |
| IV-C, Stress worlds | `(seeds 0–4, added after review and not pre-registered)` | `(seeds 0–4, added after the pre-registered runs and therefore exploratory)` |
| V-J Verification | `(a second one for the review additions of Section V-E)` | `(a second one for the exploratory analyses of Section V-E)` |
| VI-B Limitations item 1 | `yet only across ﬁve worlds per dataset and after review.` | `yet only across five worlds per dataset and after the pre-registered runs.` |

Then `grep -n -i "review" *.tex` and fix any other occurrence that refers to a past review (keep "literature review" style uses). Also grep the repo's script names, Makefile targets and README for "review" and rename user-facing mentions (e.g. a script called `review_additions.py` can stay, but the paper must not name it that way).

If the paper was in fact rejected elsewhere, that is fine and need not be mentioned. If it was rejected by IEEE Access itself with an invitation to resubmit, IEEE Access requires a separate "list of updates" document; tell the human.

### W7. Define "certified" precisely (Section III-G, Proposition 2, Discussion)

- III-G, after `The certiﬁcate is the one-sided Clopper–Pearson bound [24]` equation and the sentence `With all 20 members agreeing, LB = 0.05^{1/20} ≈ 0.861.` add:
> We use "certified" in this statistical sense only: the bound covers the plan's success probability under the ensemble distribution Q with probability at least 1 − α (Proposition 2). It is not a formal guarantee about the true world; how well it tracks a hidden truth is tested empirically in Section V-F.
- After the paragraph that begins `The second condition is demanding`, add one sentence:
> This is the same kind of guarantee that sampling-based certificates for classifier change provide relative to their sampling distribution [MARZARI24], [STEPKA25]; ours samples structural causal models rather than classifiers.
- VII Conclusion, anchor `attaches a certiﬁcate whose bound held against the truth.` Replace with `attaches a certificate whose ensemble-relative bound also held against the hidden truth in our twin worlds.`

### W8. Narrow novelty claims elsewhere

`grep -n -i -E "first|novel|new|no prior|rarely measured|never"` in the .tex. For each hit:
- Any claim that robust or ensemble-based causal recourse is new: soften to cite [7], [DOMINGUEZ22], [LI26].
- Any claim that ground-truth evaluation of causal recourse is new: cite [7], [CARMA24], [LI26], [PLECKO26] and say what is specific here (real-data-fitted twins of three datasets with a perturbed graph and stored noise; stress worlds).
- VI-A anchor `The second failure affects causal methods and is rarely measured in recourse evaluations, even though uncertainty in the causal model has been studied before [7]:` change to `... even though uncertainty in the causal model has been studied before [7], [DOMINGUEZ22], [LI26]:`.
- Present CAC as the search engine that makes the audit possible, not as a contribution; Section I already lists only three contributions, keep it that way.

### W9. Fix the existing reference list

| Ref | Change |
|---|---|
| [1] Karimi et al., ACM Comput. Surv. | `vol. 55, no. 5, pp. 1–29, 2022` → `vol. 55, no. 5, Art. no. 95, Dec. 2022, doi: 10.1145/3527848.` |
| [2] Verma et al., ACM Comput. Surv. 56(12), 2024 | Correct as is; if you can, replace `pp. 1–42` with the article number (**VERIFY** on the ACM page). |
| [3] Wachter et al., Harvard J. Law & Technol. 31(2) 841–887 | Year `2017` → `2018`. |
| [9] Jiang et al., Artif. Intell. Art. no. 104218, 2024 | Real; **VERIFY** volume 336 on ScienceDirect. |
| [16] Konstantopoulos and Tsichlas, ACM TKDD | Correct; only loosely related, keep. |
| [25] Angelopoulos and Bates | Keep, but only with the reframed sentence from W3. |
| [24], [26]–[34] classics | Not re-opened in this review; spot-check DOIs. |

All other references [4]–[8], [10]–[15], [17]–[23] were checked against publisher or Crossref records and are correct.

### W10. Front matter and biographies

- Affiliation block: remove `(Reg. Nos.: 24BCE0740, 24BCE0552, 24BCE0523; ...)`. Keep the e-mail addresses. Standard IEEE Access affiliation: `School of Computer Science and Engineering, Vellore Institute of Technology, Vellore 632014, Tamil Nadu, India`.
- Biographies (IEEE Access requires short biographies for all authors, below the references): remove `(Reg. No.: ...)` from each, and shorten Rishabh Kumar's to a neutral form; the contribution details already appear in the author-contributions note. Suggested:
  - `RISHABH KUMAR is currently pursuing the B.Tech. degree in Computer Science and Engineering with the School of Computer Science and Engineering, Vellore Institute of Technology, Vellore, India. His research interests include explainable artificial intelligence, algorithmic recourse, and auditing of machine learning systems.`
  - `SHASHWAT KARN is currently pursuing the B.Tech. degree in Computer Science and Engineering with the School of Computer Science and Engineering, Vellore Institute of Technology, Vellore, India. His research interests include structural causal models, counterfactual explanations, and automated decision-making.`
  - `VICKY KUMAR SINGH is currently pursuing the B.Tech. degree in Computer Science and Engineering with the School of Computer Science and Engineering, Vellore Institute of Technology, Vellore, India. Research interests include machine learning and model interpretability.`
  - Priyadharsini M: keep as is.
- Authorship: IEEE Access treats wrongly adding or omitting authors as a publishing-ethics breach. V. K. Singh's listed contribution is "assisted in checking the dataset preprocessing". **Flag to the human** (do not change): confirm every author meets IEEE authorship criteria; otherwise move to Acknowledgment.

### W11. AI-use disclosure (IEEE Access rule)

IEEE Access requires that use of AI-generated text be disclosed in the Acknowledgment, and that sections using it cite the AI system. If any wording from this file (Sections 4 and 5 replacement text) is used in the paper, add to the Acknowledgment:
> The authors used [name and version of the AI tool] to help survey related literature and draft wording in parts of Sections I and II; the authors checked all content and take full responsibility for it.
Leave the bracket for the human to fill. Do not omit this.

### W12. Limitations: add two honest points (Section VI-B)

Add to item 1 (Twin worlds are not the real world):
> In the original twin worlds the added true edges are drawn from the candidates most supported by the data, and CAC-R adds edges by a similar test, which may favour CAC-R; the stress worlds, which draw added edges at random, are our check on this.
Add a new item:
> 6) Ensemble size. With M' = 20 audit members the bound cannot exceed 0.861 even when every member agrees; Section V-K [new, from E2] reports how the certificate and CAC-R change with M, M' and δ.
(Only add the second sentence if E2 is run.)

### W13. Diabetes (per D3)

If D3 = A: move Diabetes rows of Tables 3–6 and 16 into an appendix table, keep all numbers, keep the "not medical advice" limitation, and keep the 1,129 total (state it includes the Diabetes applicants).

### W14. Data and code availability

Before submission make sure the GitHub repo is public, the README states the exact commands (`make v2`, `make v2-paper`), and a tagged release matches the submitted numbers. Consider archiving a release on Zenodo for a DOI (optional).

---

## 5. Text blocks to drop in

### 5.1 Narrowed novelty statement (one sentence, for the end of the Introduction or the cover letter)

> To our knowledge, this is the first work to attach to each recourse plan a statistical certificate of validity under uncertainty about the structural causal model, computed on an ensemble of models held out from the search, and to test those certificates against hidden structural causal models fitted on real data.

### 5.2 New subsection II-D: PROBABILISTIC VALIDITY GUARANTEES

> A separate line of work bounds the probability that a counterfactual stays valid when the classifier changes. Hamman et al. [HAMMAN23] define a stability measure that guarantees validity with high probability under model change for neural networks, and extend it to recourse under model multiplicity [HAMMAN24]. Marzari et al. certify the robustness of counterfactuals by sampling model changes, first with rigorous probabilistic guarantees [MARZARI24] and then for a broader class of model changes [19]. BetaRCE [STEPKA25] samples retrained models, including bootstrap-retrained ones, and places a Beta-posterior lower bound on the probability that a counterfactual remains valid. Carrizosa and Navas-Orozco [20], [21] build robust counterfactuals with statistical guarantees. All of these quantify uncertainty about the classifier while treating feature changes as independent. Our certificate has the same statistical form, a lower bound computed from successes over sampled models, but the sampled objects are structural causal models, the audit models are never used in the search, so the plan was not selected to succeed on them, and the bound can be computed for the plans of any method.

### 5.3 Paragraph for the "Prob." baseline (Section IV-B item 6, append)

> Prob. approximates the probabilistic approach of [7] with a bootstrap ensemble over a fixed graph rather than its original Gaussian-process posterior, so differences from [7] may partly reflect this approximation.

### 5.4 Cover letter paragraph (optional, for the submission system)

> The manuscript addresses a known weakness of causal algorithmic recourse: plans are usually graded by the same estimated causal model used to find them. Building on prior work on recourse under imperfect causal knowledge and on probabilistic validity guarantees, we contribute a per-plan statistical certificate under causal-model uncertainty, computed on models held out from the search, and a pre-registered evaluation against hidden structural causal models fitted on three real datasets. All code, pre-registration files and the script regenerating every reported number are public.

---

## 6. References to add (all opened and checked)

Use the keys below in the .tex (`\cite{DOMINGUEZ22}`), add the BibTeX to the .bib, and let BibTeX renumber in order of first citation. If the source uses a hand-written `thebibliography`, insert the IEEE-style entries in order of first citation and renumber every `[n]` in the text; then re-check every citation number by hand.

Priority: **MUST** = reviewers will expect it; **ADD** = strongly recommended; **OPT** = optional.

| Key | IEEE-style reference | Checked at | Priority | What it says | Cite in |
|---|---|---|---|---|---|
| DOMINGUEZ22 | R. Dominguez-Olmedo, A.-H. Karimi, and B. Schölkopf, "On the adversarial robustness of causal algorithmic recourse," in *Proc. 39th Int. Conf. Mach. Learn. (ICML)*, PMLR vol. 162, 2022, pp. 5324–5342. | https://proceedings.mlr.press/v162/dominguez-olmedo22a.html | MUST | Minimum-cost causal recourse is not robust to small uncertainty; proposes robust causal recourse. Supports the MINT-style fragility finding. | I, II-B, Table 1, VI-A |
| LI26 | M. A. Li, J. Sinnott, M. Kohandel, and A.-H. Karimi, "Robust recourse under causal graph ambiguity," arXiv:2611.34723, Nov. 2026. | https://arxiv.org/abs/2611.34723 | MUST (concurrent) | Enumerates DAGs of a CPDAG's equivalence class, fits a GP-SCM per graph, finds actions valid on all graphs or a 1 − ε weighted share; evaluates against the generating SCM; states it gives no statistical certificate. | I, II-B, Table 1, VI-A |
| STEPKA25 | I. Stępka, J. Stefanowski, and M. Lango, "Counterfactual explanations with probabilistic guarantees on their robustness to model change," in *Proc. 31st ACM SIGKDD Conf. Knowl. Discov. Data Min. (KDD) V.1*, 2025, pp. 1277–1288, doi: 10.1145/3690624.3709300. | https://arxiv.org/abs/2408.04842v4 and https://api.crossref.org/works/10.1145/3690624.3709300 | MUST | BetaRCE: Beta-posterior lower bound on counterfactual validity over sampled retrained models. Same statistical idea as the certificate, for classifier change. | I, II-D, III-G, Table 1 |
| HAMMAN23 | F. Hamman, E. Noorani, S. Mishra, D. Magazzeni, and S. Dutta, "Robust counterfactual explanations for neural networks with probabilistic guarantees," in *Proc. 40th Int. Conf. Mach. Learn. (ICML)*, PMLR vol. 202, 2023, pp. 12351–12367. | https://proceedings.mlr.press/v202/hamman23a.html | ADD | Stability measure giving high-probability validity under model change. | I, II-D |
| HAMMAN24 | "Robust algorithmic recourse under model multiplicity with probabilistic guarantees," *IEEE J. Sel. Areas Inf. Theory*, vol. 5, pp. 357–368. **VERIFY authors and year on IEEE Xplore** (the record page did not list them; likely Hamman et al., 2024). | https://par.nsf.gov/biblio/10560031 | ADD | Journal extension of HAMMAN23 to model multiplicity. If authors/year cannot be confirmed, drop it and keep HAMMAN23. | II-D |
| MARZARI24 | L. Marzari, F. Leofante, F. Cicalese, and A. Farinelli, "Rigorous probabilistic guarantees for robust counterfactual explanations," in *Proc. Eur. Conf. Artif. Intell. (ECAI)*, 2024. **VERIFY pages/DOI in the ECAI 2024 proceedings (IOS Press FAIA)**; arXiv:2407.07482. | https://arxiv.org/html/2407.07482v1 | ADD | Sampling-based probabilistic certification of counterfactual robustness; precursor of ref [19]. | I, II-D, III-G |
| UPADHYAY21 | S. Upadhyay, S. Joshi, and H. Lakkaraju, "Towards robust and reliable algorithmic recourse," in *Adv. Neural Inf. Process. Syst. (NeurIPS)*, vol. 34, 2021. | https://proceedings.neurips.cc/paper/2021/hash/8ccfb1140664a5fa63177fb6e07352f0-Abstract.html | ADD | ROAR: minimax recourse robust to bounded model parameter shifts. Baseline candidate (E3). | II-C |
| PAWELCZYK23 | M. Pawelczyk, T. Datta, J. van den Heuvel, G. Kasneci, and H. Lakkaraju, "Probabilistically robust recourse: Navigating the trade-offs between costs and robustness in algorithmic recourse," in *Proc. Int. Conf. Learn. Represent. (ICLR)*, 2023. | https://mlanthology.org/iclr/2023/pawelczyk2023iclr-probabilistically and https://arxiv.org/abs/2203.06768v4 | ADD | PROBE: user-set target invalidation rate under Gaussian noise in implementation. Baseline candidate (E1). | II-C |
| EHYAEI23 | A.-R. Ehyaei, A.-H. Karimi, B. Schölkopf, and S. Maghsudi, "Robustness implies fairness in causal algorithmic recourse," in *Proc. ACM Conf. Fairness, Accountability, Transparency (FAccT)*, 2023, pp. 984–1001, doi: 10.1145/3593013.3594057. | https://www.tkn.tu-berlin.de/bib/ehyaei2023robustness/ | ADD | Adversarially robust causal recourse. | II-B |
| KONIG23 | G. König, T. Freiesleben, and M. Grosse-Wentrup, "Improvement-focused causal recourse (ICR)," in *Proc. AAAI Conf. Artif. Intell.*, 2023. **VERIFY volume/pages on the AAAI site**; arXiv:2210.15709. | https://arxiv.org/abs/2210.15709v1 | ADD | Recourse should improve the true outcome, not only flip the prediction. | II-B |
| DETONI25 | G. De Toni, S. Teso, B. Lepri, and A. Passerini, "Time can invalidate algorithmic recourse," in *Proc. ACM Conf. Fairness, Accountability, Transparency (FAccT)*, 2025, doi: 10.1145/3715275.3732008. **VERIFY pages on the ACM DL.** | https://arxiv.org/html/2410.08007v3 | ADD | Recourse validity decays over time; causal temporal view. | II-C |
| CARMA24 | A. Majumdar and I. Valera, "CARMA: A practical framework to generate recommendations for causal algorithmic recourse at scale," in *Proc. ACM Conf. Fairness, Accountability, Transparency (FAccT)*, 2024, doi: 10.1145/3630106.3659003. | https://facctconference.org/static/papers24/facct24-118.pdf | ADD | Amortised causal recourse; evaluates causal validity under the true SCM in synthetic settings. | II-B, W8 |
| PLECKO26 | D. Plečko, C. Wang, and E. Bareinboim, "Causal algorithmic recourse: Foundations and methods," arXiv:2605.11373, May 2026. **VERIFY the second author's full name on arXiv.** | https://arxiv.org/abs/2605.11373 | ADD | Formal foundations of causal recourse; uses semi-synthetic HELOC. | II-B, W8 |
| KOTHARI24 | A. Kothari, B. Kulynych, T.-W. Weng, and B. Ustun, "Prediction without preclusion: Recourse verification with reachable sets," in *Proc. Int. Conf. Learn. Represent. (ICLR)*, 2024. | https://proceedings.iclr.cc/paper_files/paper/2024/hash/591d450c9ee7670a7bc777119d046801-Abstract-Conference.html | ADD | Verifies whether any actionable recourse exists. Relevant to the actionability metric A and to the "Block" world. | II-A |
| CARLA21 | M. Pawelczyk, S. Bielawski, J. van den Heuvel, T. Richter, and G. Kasneci, "CARLA: A Python library to benchmark algorithmic recourse and counterfactual explanation algorithms," in *Proc. NeurIPS Datasets and Benchmarks Track*, 2021. | https://neurips.cc/virtual/2021/22772 and https://arxiv.org/abs/2108.00783 | ADD | Standard recourse benchmark library. | II-A |
| JIANG24S | J. Jiang, F. Leofante, A. Rago, and F. Toni, "Robust counterfactual explanations in machine learning: A survey," in *Proc. 33rd Int. Joint Conf. Artif. Intell. (IJCAI)*, 2024, pp. 8086–8094, doi: 10.24963/ijcai.2024/894. | https://www.ijcai.org/proceedings/2024/894 | ADD | Survey of robust counterfactuals. | II-C |
| ALJALAUD24 | E. AlJalaud and M. Hosny, "Counterfactual explanation of AI models using an adaptive genetic algorithm with embedded feature weights," *IEEE Access*, vol. 12, pp. 74993–75009, 2024, doi: 10.1109/ACCESS.2024.3404043. | https://api.crossref.org/works/10.1109/ACCESS.2024.3404043 | ADD (journal fit) | Genetic counterfactual search, published in IEEE Access. | II-A |
| DASTILE24 | X. Dastile and T. Celik, "Counterfactual explanations with multiple properties in credit scoring," *IEEE Access*, vol. 12, pp. 110713–110728, 2024. **Add the DOI from IEEE Xplore.** | https://doaj.org/article/a0e34689ed664d4b96a4165f3504c816 | OPT (journal fit) | Counterfactuals for credit scoring, in IEEE Access. | II-A |
| FERRARIO22 | A. Ferrario and M. Loi, "The robustness of counterfactual explanations over time," *IEEE Access*, 2022. **VERIFY volume, pages, DOI on IEEE Xplore (document 9851645).** | https://libmast.utm.my/Record/doaj.art-e82fcdbfdb834c27881889770d9113b6 | OPT (journal fit) | Counterfactual robustness over time, in IEEE Access. | II-C |
| VONKUGELGEN22 | J. von Kügelgen, A.-H. Karimi, U. Bhatt, I. Valera, A. Weller, and B. Schölkopf, "On the fairness of causal algorithmic recourse," in *Proc. AAAI Conf. Artif. Intell.*, 2022. **VERIFY volume/pages**; arXiv:2010.06529. | https://arxiv.org/abs/2010.06529 | OPT | Fairness of causal recourse. | II-B |
| NGUYEN23 | D. Nguyen, N. Bui, and V. A. Nguyen, "Distributionally robust recourse action," in *Proc. Int. Conf. Learn. Represent. (ICLR)*, 2023. | https://iclr.cc/virtual/2023/poster/11722 | OPT | DiRRAc: distributionally robust recourse over model shifts. | II-C |
| USTUN19 | B. Ustun, A. Spangher, and Y. Liu, "Actionable recourse in linear classification," in *Proc. Conf. Fairness, Accountability, Transparency (FAT\*)*, 2019, doi: 10.1145/3287560.3287566. | https://arxiv.org/abs/1809.06514v1 | OPT | Foundational actionable recourse. | II-A |
| WEILBACH24 | J. Weilbach, S. Gerwinn, M. Kandemir, and M. Fraenzle, "Estimation of counterfactual interventions under uncertainties," in *Proc. Asian Conf. Mach. Learn. (ACML)*, PMLR vol. 222, 2024, pp. 1463–1478. | https://proceedings.mlr.press/v222/weilbach24a.html | OPT | Counterfactual interventions under model uncertainty. | II-B |
| FRIEDMAN99 | N. Friedman, M. Goldszmidt, and A. Wyner, "Data analysis with Bayesian networks: A bootstrap approach," in *Proc. 15th Conf. Uncertainty Artif. Intell. (UAI)*, 1999. **VERIFY pages.** | https://ai.stanford.edu/~nir/Abstracts/FGW2.html | OPT | Bootstrapping graph structure; precedent for CAC-R's bootstrap edges. | III-F |
| LEICANDES21 | L. Lei and E. J. Candès, "Conformal inference of counterfactuals and individual treatment effects," *J. R. Stat. Soc. Ser. B*, vol. 83, no. 5, pp. 911–938, 2021. | https://econpapers.repec.org/RePEc:bla:jorssb:v:83:y:2021:i:5:p:911-938 | OPT | Only if any conformal framing is kept. | II-C |
| KONIG25P | G. König, H. Fokkema, T. Freiesleben, C. Mendler-Dünner, and U. von Luxburg, "Performative validity of recourse explanations," arXiv:2506.15366, 2025. **VERIFY venue** (a citing paper lists NeurIPS 2025). | https://arxiv.org/html/2506.15366v2 | OPT | Recourse changes the data and can invalidate itself. | VI-B |

Minimum set: the 4 MUST plus HAMMAN23, MARZARI24, UPADHYAY21, PAWELCZYK23, EHYAEI23, KONIG23, CARMA24, PLECKO26, JIANG24S and ALJALAUD24 (14 entries). That keeps the list near 48 references, normal for IEEE Access.

### 6.1 BibTeX

```bibtex
@inproceedings{DOMINGUEZ22,
  author    = {Dominguez-Olmedo, Ricardo and Karimi, Amir-Hossein and Sch{\"o}lkopf, Bernhard},
  title     = {On the Adversarial Robustness of Causal Algorithmic Recourse},
  booktitle = {Proceedings of the 39th International Conference on Machine Learning},
  series    = {Proceedings of Machine Learning Research},
  volume    = {162},
  pages     = {5324--5342},
  year      = {2022},
  url       = {https://proceedings.mlr.press/v162/dominguez-olmedo22a.html}
}

@misc{LI26,
  author        = {Li, M. A. and Sinnott, J. and Kohandel, M. and Karimi, Amir-Hossein},
  title         = {Robust Recourse under Causal Graph Ambiguity},
  year          = {2026},
  month         = nov,
  eprint        = {2611.34723},
  archivePrefix = {arXiv},
  note          = {arXiv:2611.34723}
}

@inproceedings{STEPKA25,
  author    = {St{\k{e}}pka, Ignacy and Stefanowski, Jerzy and Lango, Miko{\l}aj},
  title     = {Counterfactual Explanations with Probabilistic Guarantees on their Robustness to Model Change},
  booktitle = {Proceedings of the 31st ACM SIGKDD Conference on Knowledge Discovery and Data Mining V.1},
  pages     = {1277--1288},
  year      = {2025},
  doi       = {10.1145/3690624.3709300}
}

@inproceedings{HAMMAN23,
  author    = {Hamman, Faisal and Noorani, Erfaun and Mishra, Saumitra and Magazzeni, Daniele and Dutta, Sanghamitra},
  title     = {Robust Counterfactual Explanations for Neural Networks With Probabilistic Guarantees},
  booktitle = {Proceedings of the 40th International Conference on Machine Learning},
  series    = {Proceedings of Machine Learning Research},
  volume    = {202},
  pages     = {12351--12367},
  year      = {2023},
  url       = {https://proceedings.mlr.press/v202/hamman23a.html}
}

% VERIFY authors and year on IEEE Xplore before using
@article{HAMMAN24,
  author  = {TODO},
  title   = {Robust Algorithmic Recourse Under Model Multiplicity With Probabilistic Guarantees},
  journal = {IEEE Journal on Selected Areas in Information Theory},
  volume  = {5},
  pages   = {357--368},
  year    = {TODO}
}

@inproceedings{MARZARI24,
  author    = {Marzari, Luca and Leofante, Francesco and Cicalese, Ferdinando and Farinelli, Alessandro},
  title     = {Rigorous Probabilistic Guarantees for Robust Counterfactual Explanations},
  booktitle = {Proceedings of the European Conference on Artificial Intelligence (ECAI)},
  year      = {2024},
  note      = {arXiv:2407.07482. VERIFY pages and DOI}
}

@inproceedings{UPADHYAY21,
  author    = {Upadhyay, Sohini and Joshi, Shalmali and Lakkaraju, Himabindu},
  title     = {Towards Robust and Reliable Algorithmic Recourse},
  booktitle = {Advances in Neural Information Processing Systems},
  volume    = {34},
  year      = {2021},
  url       = {https://proceedings.neurips.cc/paper/2021/hash/8ccfb1140664a5fa63177fb6e07352f0-Abstract.html}
}

@inproceedings{PAWELCZYK23,
  author    = {Pawelczyk, Martin and Datta, Teresa and van den Heuvel, Johannes and Kasneci, Gjergji and Lakkaraju, Himabindu},
  title     = {Probabilistically Robust Recourse: Navigating the Trade-offs between Costs and Robustness in Algorithmic Recourse},
  booktitle = {International Conference on Learning Representations (ICLR)},
  year      = {2023}
}

@inproceedings{EHYAEI23,
  author    = {Ehyaei, Ahmad-Reza and Karimi, Amir-Hossein and Sch{\"o}lkopf, Bernhard and Maghsudi, Setareh},
  title     = {Robustness Implies Fairness in Causal Algorithmic Recourse},
  booktitle = {Proceedings of the ACM Conference on Fairness, Accountability, and Transparency (FAccT)},
  pages     = {984--1001},
  year      = {2023},
  doi       = {10.1145/3593013.3594057}
}

@inproceedings{KONIG23,
  author    = {K{\"o}nig, Gunnar and Freiesleben, Timo and Grosse-Wentrup, Moritz},
  title     = {Improvement-Focused Causal Recourse ({ICR})},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence},
  year      = {2023},
  note      = {arXiv:2210.15709. VERIFY volume and pages}
}

@inproceedings{DETONI25,
  author    = {De Toni, Giovanni and Teso, Stefano and Lepri, Bruno and Passerini, Andrea},
  title     = {Time Can Invalidate Algorithmic Recourse},
  booktitle = {Proceedings of the ACM Conference on Fairness, Accountability, and Transparency (FAccT)},
  year      = {2025},
  doi       = {10.1145/3715275.3732008}
}

@inproceedings{CARMA24,
  author    = {Majumdar, Ayan and Valera, Isabel},
  title     = {{CARMA}: A Practical Framework to Generate Recommendations for Causal Algorithmic Recourse at Scale},
  booktitle = {Proceedings of the ACM Conference on Fairness, Accountability, and Transparency (FAccT)},
  year      = {2024},
  doi       = {10.1145/3630106.3659003}
}

@misc{PLECKO26,
  author        = {Ple{\v{c}}ko, Drago and Wang, C. and Bareinboim, Elias},
  title         = {Causal Algorithmic Recourse: Foundations and Methods},
  year          = {2026},
  month         = may,
  eprint        = {2605.11373},
  archivePrefix = {arXiv},
  note          = {arXiv:2605.11373}
}

@inproceedings{KOTHARI24,
  author    = {Kothari, Avni and Kulynych, Bogdan and Weng, Tsui-Wei and Ustun, Berk},
  title     = {Prediction without Preclusion: Recourse Verification with Reachable Sets},
  booktitle = {International Conference on Learning Representations (ICLR)},
  year      = {2024}
}

@inproceedings{CARLA21,
  author    = {Pawelczyk, Martin and Bielawski, Sascha and van den Heuvel, Johannes and Richter, Tobias and Kasneci, Gjergji},
  title     = {{CARLA}: A Python Library to Benchmark Algorithmic Recourse and Counterfactual Explanation Algorithms},
  booktitle = {Proceedings of the Neural Information Processing Systems Track on Datasets and Benchmarks},
  year      = {2021}
}

@inproceedings{JIANG24S,
  author    = {Jiang, Junqi and Leofante, Francesco and Rago, Antonio and Toni, Francesca},
  title     = {Robust Counterfactual Explanations in Machine Learning: A Survey},
  booktitle = {Proceedings of the 33rd International Joint Conference on Artificial Intelligence (IJCAI)},
  pages     = {8086--8094},
  year      = {2024},
  doi       = {10.24963/ijcai.2024/894}
}

@article{ALJALAUD24,
  author  = {AlJalaud, Ebtisam and Hosny, Manar},
  title   = {Counterfactual Explanation of {AI} Models Using an Adaptive Genetic Algorithm With Embedded Feature Weights},
  journal = {IEEE Access},
  volume  = {12},
  pages   = {74993--75009},
  year    = {2024},
  doi     = {10.1109/ACCESS.2024.3404043}
}

@article{DASTILE24,
  author  = {Dastile, Xolani and Celik, Turgay},
  title   = {Counterfactual Explanations With Multiple Properties in Credit Scoring},
  journal = {IEEE Access},
  volume  = {12},
  pages   = {110713--110728},
  year    = {2024},
  note    = {VERIFY DOI on IEEE Xplore}
}

@article{FERRARIO22,
  author  = {Ferrario, Andrea and Loi, Michele},
  title   = {The Robustness of Counterfactual Explanations Over Time},
  journal = {IEEE Access},
  year    = {2022},
  note    = {VERIFY volume, pages, DOI (IEEE Xplore document 9851645)}
}

@inproceedings{VONKUGELGEN22,
  author    = {von K{\"u}gelgen, Julius and Karimi, Amir-Hossein and Bhatt, Umang and Valera, Isabel and Weller, Adrian and Sch{\"o}lkopf, Bernhard},
  title     = {On the Fairness of Causal Algorithmic Recourse},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence},
  year      = {2022},
  note      = {arXiv:2010.06529. VERIFY volume and pages}
}

@inproceedings{NGUYEN23,
  author    = {Nguyen, Duy and Bui, Ngoc and Nguyen, Viet Anh},
  title     = {Distributionally Robust Recourse Action},
  booktitle = {International Conference on Learning Representations (ICLR)},
  year      = {2023}
}

@inproceedings{USTUN19,
  author    = {Ustun, Berk and Spangher, Alexander and Liu, Yang},
  title     = {Actionable Recourse in Linear Classification},
  booktitle = {Proceedings of the Conference on Fairness, Accountability, and Transparency (FAT*)},
  year      = {2019},
  doi       = {10.1145/3287560.3287566}
}

@inproceedings{WEILBACH24,
  author    = {Weilbach, Juliane and Gerwinn, Sebastian and Kandemir, Melih and Fraenzle, Martin},
  title     = {Estimation of Counterfactual Interventions under Uncertainties},
  booktitle = {Proceedings of the 15th Asian Conference on Machine Learning},
  series    = {Proceedings of Machine Learning Research},
  volume    = {222},
  pages     = {1463--1478},
  year      = {2024}
}

@inproceedings{FRIEDMAN99,
  author    = {Friedman, Nir and Goldszmidt, Mois{\'e}s and Wyner, Abraham},
  title     = {Data Analysis with {B}ayesian Networks: A Bootstrap Approach},
  booktitle = {Proceedings of the 15th Conference on Uncertainty in Artificial Intelligence (UAI)},
  year      = {1999},
  note      = {VERIFY pages}
}

@article{LEICANDES21,
  author  = {Lei, Lihua and Cand{\`e}s, Emmanuel J.},
  title   = {Conformal Inference of Counterfactuals and Individual Treatment Effects},
  journal = {Journal of the Royal Statistical Society Series B},
  volume  = {83},
  number  = {5},
  pages   = {911--938},
  year    = {2021}
}

@misc{KONIG25P,
  author        = {K{\"o}nig, Gunnar and Fokkema, Hidde and Freiesleben, Timo and Mendler-D{\"u}nner, Celestine and von Luxburg, Ulrike},
  title         = {Performative Validity of Recourse Explanations},
  year          = {2025},
  eprint        = {2506.15366},
  archivePrefix = {arXiv},
  note          = {VERIFY venue}
}
```

Corrected existing entries:
```bibtex
% [1]
@article{KARIMI22SURVEY,
  author  = {Karimi, Amir-Hossein and Barthe, Gilles and Sch{\"o}lkopf, Bernhard and Valera, Isabel},
  title   = {A Survey of Algorithmic Recourse: Contrastive Explanations and Consequential Recommendations},
  journal = {ACM Computing Surveys},
  volume  = {55},
  number  = {5},
  pages   = {95:1--95:29},
  month   = dec,
  year    = {2022},
  doi     = {10.1145/3527848}
}
% [3]: change year only
%   year = {2018}   % Harvard J. Law & Technol., vol. 31, no. 2, pp. 841--887
```

---

## 7. New experiments (all exploratory, not pre-registered)

Put results in a new subsection **V-K ADDITIONAL EXPLORATORY ANALYSES** (or an appendix if over 20 pages), generated by a new script that the paper-numbers script calls. Label every new table "Exploratory, not pre-registered." Keep seeds, applicants, twin worlds and stress worlds exactly as in the existing study. Report the same columns as Table 7 (Promised, U own, U true, First, U shift, Cost) plus black-box queries.

### E1. PROBE-style baseline (recommended)

- **Why:** reviewers will ask how CAC-R compares to a standard robust-recourse method. PROBE [PAWELCZYK23] targets robustness to noisy implementation of the recourse; it is point-based, so it also tests whether generic robustness substitutes for causal robustness.
- **Code:** no official code repository was found (the arXiv paper says only that it used CARLA's recourse implementations, and CARLA's method list at https://github.com/carla-recourse/CARLA does not include PROBE or ROAR). Implement it yourself in the repo's baseline module; call it "PROBE-style" in the paper.
- **Spec (from the paper):** the user sets a target invalidation rate r; PROBE minimises a loss that (i) penalises the estimated invalidation rate of x' above r, where invalidation means f(x' + ε) = 0 with ε ~ N(0, σ²I), (ii) pulls x' toward the decision boundary like Wachter, and (iii) keeps x' close to x.
- **Black-box version for XGBoost:** reuse the Wachter baseline's L-BFGS-B with finite differences and restarts (Section IV-B item 2), on range-scaled features, adding the term `λ_IR · max(0, IR_hat(x') − r)` where `IR_hat` is a Monte Carlo estimate with S = 100 noise draws (fixed seed per applicant). Settings to report: r = 0.1, σ = 0.05 in range-scaled units, λ_IR chosen on training applicants only from {1, 5, 10}. Apply the same immutable features, direction rules and 3-change limit as other baselines; return top k = 5.
- **Evaluate:** real data (Table 3 style, seed 42, plus 10 seeds if cheap) and twin worlds (original and stress). Add it to the certificate calibration pool only if the calibration script handles a new method without changing existing numbers; otherwise report its certificates separately.
- **Expected story to check (do not write before seeing numbers):** if PROBE-style still loses usability after replay on HELOC, that supports the claim that robustness to classifier or implementation noise is not robustness to causal-model error.

### E2. Ensemble size and δ sensitivity (recommended)

- Grid on twin worlds (5 worlds × Adult, German, HELOC; original worlds; stress worlds if compute allows):
  - Search ensemble M ∈ {5, 10, 20} with δ ∈ {0, 0.1, 0.2} (δ = 0 is the worst-case rule, the analogue of Li et al.'s all-graphs criterion).
  - Audit ensemble M' ∈ {10, 20, 40}. Maximum possible bound with all members agreeing at α = 0.05: 0.05^(1/10) = 0.741, 0.05^(1/20) = 0.861, 0.05^(1/40) = 0.928.
- Report: U true, First, cost of first plan, queries for CAC-R; certificate AUC, Brier, and the share of plans whose bound is below their true success rate (coverage), per M'.
- One small table plus one line plot (U true and AUC vs M), produced by the plotting code.

### E3. ROAR-style baseline (optional)

- ROAR [UPADHYAY21]: minimise worst-case loss plus cost over bounded perturbations of model parameters (box or p-norm ball of radius δ_max); for non-linear models the paper uses a local linear approximation (LIME). No official code found.
- Black-box version: fit a local linear surrogate of p+ around x (sample 1,000 points in a range-scaled neighbourhood, weighted ridge), solve the minimax in closed form for the linear model as in the paper, then project to actionable values on the grids. Report δ_max chosen on training data.
- Evaluate as E1.

### E4. Reversed-edge and non-additive twin worlds (optional, addresses a stated limitation)

- New stress variant: reverse 10% of expert edges where reversal keeps the graph acyclic and never points into an immutable root; and/or make noise non-additive for two continuous nodes (e.g. multiplicative `X_j = f_j(PA_j) · (1 + U_j)`).
- Same 5 seeds per dataset; report as an extra stress table. Update Limitations item 1 accordingly.

---

## 8. Final checklist before submission

Paper content
- [ ] W1–W14 done; each committed separately.
- [ ] Contribution list matches D1; novelty sentence from 5.1 present; no sentence claims ensemble-robust causal recourse or ground-truth evaluation is new by itself.
- [ ] New subsection II-D present; II-B no longer says all approaches assume the given graph; [25] framing fixed.
- [ ] Table 1 has the three new rows and "MINT-style".
- [ ] "MINT" renamed in text, tables and figures (regenerated from code).
- [ ] No "after peer review" / "after review" / "review additions" left (`grep -n -i review`).
- [ ] "Certified" defined in III-G and the abstract (D2).
- [ ] Reference [3] year 2018; [1] article number; every VERIFY item resolved or the entry dropped.
- [ ] Every `\cite` key resolves; no "?" in the PDF; numbering in order of first citation.
- [ ] New experiments labelled exploratory; numbers come from scripts; pre-registration files unchanged (hashes still verify).
- [ ] Full test suite passes; `make v2-paper` regenerates the PDF without manual edits.

IEEE Access requirements (from the IEEE Access submission checklist and submission guidelines, checked 15 Dec 2026: https://ieeeaccess.ieee.org/wp-content/uploads/2025/09/IEEE-Access-Submission-Checklist.pdf and https://ieeeaccess.ieee.org/authors/submission-guidelines/)
- [ ] IEEE Access template, double column, single spaced; source (LaTeX) and PDF with identical content; each file ≤ 40 MB.
- [ ] All authors in both source and PDF; authorship decided carefully (see W10 flag).
- [ ] Submitting author has a public, populated ORCID linked to the account.
- [ ] Short biographies for all authors below the references.
- [ ] Every abbreviation defined at first use in the body, even if defined in the abstract (SCM, CAC, CAC-R, CAC-D, MINT, HELOC, AUC, etc.).
- [ ] 3 to 10 keywords (the draft has 7 index terms; fine).
- [ ] Article type: Research Article.
- [ ] Under 20 pages (appendices excluded).
- [ ] References accurate and none retracted.
- [ ] Not under review anywhere else at the same time.
- [ ] AI-generated text disclosed in the Acknowledgment (W11).
- [ ] If this is a resubmission of a paper IEEE Access rejected with an invitation to resubmit: a separate "list of updates" document is required.
- [ ] Proofread grammar carefully; IEEE Access says poor grammar leads to immediate rejection.
- Note: IEEE Access review is single-anonymised (reviewers see author names), with at least two reviews and an accept or reject decision (no revision rounds): https://ieeeaccess.ieee.org/authors/stages-of-peer-review/. The guidelines page lists an article processing charge of US$2,160 plus local taxes, but the same page also has an older FAQ without an amount; the human should confirm the current fee before submitting.

Report back to the human with: the list of commits, any VERIFY items you could not resolve, new numbers from E1/E2 in one short table, the final page count, and anything you flagged with TODO(human).

---

## 9. What this review could not open (so treat with care)

- DBLP and AAAI pages (bot protection): venues for KONIG23 and VONKUGELGEN22 come from search listings; volume/pages not confirmed.
- ACM DL page for DETONI25 did not load; DOI from the ACM listing in search results.
- IEEE Xplore abstract pages came back empty: authors/year of HAMMAN24, DOI of DASTILE24, volume/pages/DOI of FERRARIO22 not confirmed.
- ECAI 2024 proceedings page for MARZARI24 not opened; arXiv version opened.
- No official code repository found for ROAR or PROBE (checked both arXiv papers and the CARLA repository).
- References [24] and [26]–[34] of the draft (classics) were not re-opened.

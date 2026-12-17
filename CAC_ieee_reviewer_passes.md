# IEEE Access reviewer-style passes on the revised paper

Paper: "When Valid Counterfactuals Fail as Actions: Certified Causal Recourse Under Model Uncertainty" (revised main.pdf, 18 pages, built 16 Dec 2026).
Prepared 16 Dec 2026. Builds on CAC_revised_paper_review.md; items from that review are repeated here only where they affect the decision, and every item says whether it is NEW or EARLIER.

---

## 1. Likely decision

**Most likely first decision: "Reject (updates required before resubmission)", followed by Accept after one resubmission if the fixes below are made. Desk rejection is unlikely.**

Why:
- It clears the desk check. The topic is in scope, the paper presents a clear advance (a held-out, per-plan certificate under causal-model uncertainty, tested against a hidden truth), and the English is good. IEEE Access asks for "a clear advance over the state-of-the-art" at the desk stage and says articles "are not necessarily expected to have a high level of novelty" but must be "distinct from previous publications and technically sound". The paper meets that bar.
- The risk is in the review. IEEE Access only has Accept (minor edits) or Reject. A reviewer who wants new analyses, not just wording changes, has to pick "Reject (updates required)". I expect at least one reviewer to ask for new analyses, mainly because of three gaps found in pass 2 (items N1 to N3 below). The strongest is that the headline certificate result (AUC 0.932 vs 0.572) is compared against a predictor that cannot rank most plans.
- A first-round Accept is possible if both reviewers are applied-ML generalists, but I would not plan on it.
- Avoidable administrative risks: the bracketed AI-tool placeholder in the Acknowledgment, the abstract above 250 words, and missing author photos. Fix these before submission; they cost nothing.

My own judgment, separate from what people report: the science is sound and unusually careful for a student paper (pre-registration, all failures in the denominator, two failed hypotheses reported). The weak point is not honesty or rigour but the certificate's evidence. The paper argues the audit ensemble must be held out, yet never shows what goes wrong without it, and it compares the certificate only with a weak baseline. Closing those two gaps turns a good paper into a convincing one.

**Update after passes 3 to 9 (section 8).** The likely decision does not change: first "Reject (updates required)", then Accept after one resubmission. The extra passes make that first outcome more likely, not less, because they add objections a reviewer can raise without any new experiment: the real-data headline grades CAC with its own model (O1), the expert graphs and action rules are never shown (C1), [7]'s lower-confidence-bound constraint is not discussed next to the novelty claim (R1), and the conclusion overstates how well the bound held on Adult (S1, O2). All of these are text fixes or use saved runs. If they and N1 to N3 are fixed before submission, a first-round Accept becomes a realistic outcome.

---

## 2. What people report about IEEE Access, and what held up

I could not open Reddit or Academia Stack Exchange from here (both refused the connection), so no claim below rests on them. I used IEEE Access's own pages, the IEEE Access template instructions, author reports on Peeref, and one commercial guide, and kept only claims that the official pages confirm or that several reports agree on.

### Kept

| # | Claim | Holds up because | Sources |
|---|---|---|---|
| K1 | Decisions are binary: Accept (minor edits), Reject with updates required (one resubmission allowed), or Reject without resubmission. There is no "major revision". | Official pages | [Reviewer guidelines](https://ieeeaccess.ieee.org/reviewers/reviewer-guidelines/), [Stages of peer review](https://ieeeaccess.ieee.org/authors/stages-of-peer-review/) |
| K2 | At least 2 independent reviewers, single-anonymised; the Associate Editor decides. | Official | [Rapid peer review](https://ieeeaccess.ieee.org/about/rapid-peer-review/), [Stages of peer review](https://ieeeaccess.ieee.org/authors/stages-of-peer-review/) |
| K3 | Before review there are three checks: an administrative check (grammar, formatting, template), an integrity check (similarity to published work, including the authors' own, and duplicate submission), and a scope-and-quality check by an editor that can desk reject "without detailed reviewer feedback". | Official | [Stages of peer review](https://ieeeaccess.ieee.org/authors/stages-of-peer-review/) |
| K4 | Poor grammar leads to immediate rejection, and authors must run the IEEE grammar checker. | Official | [Preparing your article](https://ieeeaccess.ieee.org/authors/preparing-your-article/), [Submission checklist](https://ieeeaccess.ieee.org/wp-content/uploads/2025/09/IEEE-Access-Submission-Checklist.pdf) |
| K5 | Reviewers judge technical strength ("benchmarking and validation", "technical flaws"), contribution ("comparison to the state of the art"), and presentation ("reproducibility of the experiments"). High novelty is not required; being distinct and technically sound is. | Official | [Reviewer information (PDF)](https://ieeeaccess.ieee.org/wp-content/uploads/2025/09/Reviewer-Information.pdf), [Reviewer guidelines](https://ieeeaccess.ieee.org/reviewers/reviewer-guidelines/) |
| K6 | About 20% acceptance; about 4 weeks to a decision; reviewers get 7 days. | Official (self-reported by the journal) | [Rapid peer review](https://ieeeaccess.ieee.org/about/rapid-peer-review/), [Reviewer guidelines](https://ieeeaccess.ieee.org/reviewers/reviewer-guidelines/) |
| K7 | Abstract must be 150 to 250 words; author photos go with the biographies. | IEEE Access template instructions (a hosted copy of "Preparation of Papers for IEEE ACCESS"; check your own template file) | [Template instructions (copy)](https://txt.github.io/se4ai24/access.pdf) |
| K8 | AI-generated content must be disclosed in the Acknowledgment and the AI system named. | Official | [Preparing your article](https://ieeeaccess.ieee.org/authors/preparing-your-article/) |
| K9 | Authorship must be settled before submission; adding or omitting authors is a publishing-ethics breach. Keep under 20 pages. A resubmission after rejection needs a separate "list of updates". | Official | [Submission checklist](https://ieeeaccess.ieee.org/wp-content/uploads/2025/09/IEEE-Access-Submission-Checklist.pdf) |
| K10 | In practice, many papers get "Reject, updates required" first and are accepted after resubmission; outcomes depend a lot on which reviewers you get; reviewers often ask for more comparison experiments, and some ask authors to cite specific papers. | Several author reports agree, and it fits K1 and K5. IEEE also says reviewers suggesting irrelevant or excessive references of their own is unethical, so you can decline such requests politely. | [Peeref author reports (2023)](https://peeref.com/journals/reviews?jid=10017), [Reviewer guidelines](https://ieeeaccess.ieee.org/reviewers/reviewer-guidelines/) |

### Dropped

| Claim | Why dropped |
|---|---|
| SciRev statistics for IEEE Access (time to first decision, desk-rejection time) | The SciRev page I could reach showed reviews of other journals, not IEEE Access, so I could not check the figures. |
| "Submission readiness is the most common reason for desk rejection" (Manusights) | Based on an unpublished company sample with no size or dates. The guide itself says it is not official guidance. |
| "IEEE Access is predatory" | Searches returned only general writing about predatory mega-journals, nothing specific and credible about IEEE Access. It is published by IEEE and peer reviewed as above. |
| "IEEE Access has become stricter" | Only a few 2023 author comments on one site; plausible but not confirmed, so not used for the verdict. |

The one commercial guide's list of rejection reasons (weak baselines, unclear novelty, thin validation) was not used as evidence on its own, but it matches K5, so those points are covered through K5.

---

## 3. Pass 1: the paper against the checked list

| Check | Result | Item |
|---|---|---|
| K3 administrative: template, formatting | IEEE Access template used; header DOI line changed to "Not assigned; manuscript under review" | EARLIER #16 (low) |
| K3/K7 abstract 150–250 words | About 264 words | EARLIER #2 (fix before submission) |
| K7 author photos | Biographies have no photos | NEW A1 |
| K4 grammar | Good overall; a few awkward or informal sentences | NEW A2 (low) |
| K3 integrity: similarity incl. own work | Earlier draft text mentioned a past review cycle. If any version is on arXiv, a thesis or the GitHub README, similarity software will match it; that is fine if it is your own preprint, but if this paper was rejected by IEEE Access before, a "list of updates" is required (K9) | NEW A3 (confirm) |
| K5 benchmarking vs state of the art | All causal and robust baselines are your own re-implementations (MINT-style, Prob., PROBE-style); no ROAR-style baseline | EARLIER, raised in importance: see N4 |
| K5 technical flaws | Certificate comparison baseline is weak; held-out claim not demonstrated; ensemble ablation confounded | NEW N1, N2, N3 |
| K5 reproducibility | Code link and make targets given; no runtime or hardware reported | NEW N6 |
| K8 AI disclosure | Placeholder "[name and version of the AI tool]" still in the Acknowledgment | EARLIER #1 (fix before submission) |
| K9 authorship | V. K. Singh's listed contribution may not meet IEEE criteria | EARLIER #4 (your call) |
| K9 length | 18 pages, fine | OK |
| References relevant (K5, reviewer guidelines) | The origins paragraph cites about 30 papers; reviewers check "references... applicable and sufficient" and whether some "should be removed" | EARLIER #3 |

---

## 4. Pass 2: expert review (causal recourse, certification, experiments)

### N1 (NEW, high). The certificate is compared with a predictor that cannot rank most plans
- Where: V-F (p. 11), Table 12 (p. 13), abstract ("AUC 0.932 vs. 0.572"), Table 17 H6.
- Text: "agreement predicts true success with an AUC of 0.932 against 0.572 for single-M replay"; Table 12 caption: "single-M replay ('single', the method-side R)".
- Problem: method-side R is a 0/1 value. A causal method's proposal is its own replayed record, so its promised plans are nearly always approved under its own M (Table 7: U own is 97.7 to 100.0 for MINT-style, CAC, CAC-D and CAC-R). For those plans R is almost constant, so it can barely rank them and its AUC is pulled toward 0.5 by construction. A reviewer will see the 0.932 vs 0.572 comparison as beating a strawman, and it is the paper's headline number for the certificate.
- Fix: add stronger comparators to Table 12, computed on the same 27,608 plans with no new search runs:
  1. the continuous margin under the method's own M, p+(x̃) − τ;
  2. the search-ensemble agreement K_search/M (for CAC-R plans, and for other methods' plans replayed in the search ensemble);
  3. an equation-only audit ensemble (bootstrap equations, expert graph only).
  Keep 0.932 vs 0.572 in the table, but have the abstract quote the strongest comparator. If the certificate still wins clearly, the claim becomes much harder to dispute. If a simpler score does as well, say so; the held-out bound still has the coverage property the others lack.

### N2 (NEW, high). The paper says the audit ensemble must be held out, but never shows why
- Where: III-G (p. 6).
- Text: "The count of search members in which a selected plan succeeds carries an upward bias, since the plan was chosen specifically to succeed in them. We thus construct a second, audit ensemble".
- Problem: this is the core design choice behind the certificate, and it is asserted, not measured. A reviewer in this area will ask for the evidence.
- Fix: for CAC-R plans, add one row or a small table comparing (a) the Clopper–Pearson bound computed on the search ensemble (M = 10) with (b) the bound on the audit ensemble (M′ = 20), against the true success rate in the twin worlds. If (a) overstates true success, that demonstrates the bias and justifies the design in one table. Label it exploratory.

### N3 (NEW, medium-high). The CAC-R vs Prob. comparison mixes two differences
- Where: V-E (p. 9), IV-B item 6 (p. 7).
- Text: "It closes almost the whole gap of MINT, showing that much of the gain stems from imposing equation uncertainty onto the planning process." and "The method differs from CAC-R only in the fixed graph and cheapest-plan search."
- Problem: Prob. differs from CAC-R in two ways at once (fixed graph and cheapest-plan search), so the paper cannot say whether the added edges, the search, or the equation bootstrap does the work. The conclusion's claim about "graph, equations" uncertainty rests on this.
- Fix: run one ablation, CAC-R with the expert graph only (bootstrap equations, same evolutionary search, M = 10, δ = 0.1), in the original and stress twin worlds. Report U true and first-plan success next to CAC-R and Prob. Label it exploratory. If time is short, at least soften the sentence to "much of the gain appears to stem from..." and name the confound in VI-B.

### N4 (raised from EARLIER, medium). Every robustness baseline is a re-implementation
- Where: IV-B, V-K, VI-B item 5.
- Problem: MINT-style, Prob. and PROBE-style are your own versions, and ROAR (Upadhyay et al. [25]) is cited but not compared. K5 says reviewers judge "comparison to the state of the art". The paper is honest about the re-implementations, which helps, but a reviewer may still ask for at least one robust-recourse baseline.
- Fix: either run the ROAR-style baseline from the first instruction file (E3), or add to VI-B item 5: "No official code exists for ROAR [25] or PROBE [26]; our PROBE-style baseline is a re-implementation and a ROAR-style baseline was not run." The second option costs one sentence.

### N5 (NEW, medium). Calibration intervals treat correlated plans as independent
- Where: Table 11 and Fig. 4(b) (pp. 10, 12).
- Text: Table 11 caption: "with a 95% Wilson interval".
- Problem: the 27,608 plans come from 900 applicants in 15 worlds, with up to 5 plans per applicant per method. Plans from the same applicant and world are correlated, so Wilson intervals are too narrow and overstate precision.
- Fix: replace with intervals from a bootstrap over applicants within worlds (the same applicant-cluster bootstrap the paper already uses in IV-D), or add one sentence saying the Wilson intervals ignore clustering and are indicative only.

### N6 (NEW, medium). No runtime or hardware
- Where: V-A "Effort and search cost", VI-B item 2.
- Problem: costs are given only in black-box queries (CAC 1,305; CAC-R about 14,000; PROBE-style millions). Reviewers check reproducibility (K5) and practitioners will ask how long a plan takes.
- Fix: add mean wall-clock seconds per applicant for CAC, CAC-R and MINT-style, and the CPU and memory used, in Table 3 or the text.

### N7 (NEW, medium). Three of four real datasets are at the ceiling
- Where: V-A, Table 3, Table 4.
- Text: "On Adult, German, and Diabetes, most methods serve nearly everyone."
- Problem: the real-data benchmark (contribution 3) separates methods only on HELOC. A reviewer may say the benchmark says little beyond one dataset.
- Fix: say it plainly in VI-C as a threat to validity and point out that this is why the twin and stress worlds carry the main evidence. One or two sentences.

### N8 (NEW, low-medium). What Q is conditioned on
- Where: Proposition 2 (p. 6).
- Problem: the search and audit ensembles are both built from the same training rows, so they are independent only given the data, and Q is the bootstrap distribution for that dataset. The proof is right, but a statistician reviewer will want it stated.
- Fix: add to Proposition 2: "Q is the distribution of the ensemble procedure given the training data; independence of the audit members holds conditionally on that data."

### N9 (NEW, low). Practical meaning of the bound
- Where: III-G, VI-A.
- Problem: with M′ = 20 the bound cannot exceed 0.861, so no plan can be certified above 86%. A reader will ask how a user should act on, say, 0.42.
- Fix: one sentence in VI-A suggesting use: rank plans by the bound and show the bound to the applicant, or abstain below a threshold; and note M′ = 40 lifts the ceiling to 0.928 (Table 21).

### Earlier items that matter for the decision
- EARLIER #1 AI-tool placeholder (fix before submission).
- EARLIER #2 abstract over 250 words (K7).
- EARLIER #3 origins paragraph cites about 30 papers (reference relevance).
- EARLIER #4 authorship confirmation (K9).
- EARLIER #5 and #6 wrong section references and the M′ notation clash: small, but reviewers read Proposition 2 closely.

---

## 5. Mock reviewer report (IEEE Access style)

**Summary.** The paper studies algorithmic recourse when the structural causal model used to plan actions is itself uncertain. It proposes CAC, an evolutionary search over admissible actions scored after causal replay, and CAC-R, which accepts a plan only if it succeeds in at least a 1 − δ share of a bootstrap ensemble of SCMs whose graphs add data-supported edges. Each plan from any method receives a one-sided Clopper–Pearson lower bound computed on a separate audit ensemble. A pre-registered benchmark on four datasets shows that proposal validity overstates usable recourse, and semi-synthetic twin worlds with a hidden true SCM show that single-model causal methods overstate their own success, while CAC-R and the certificate track the hidden truth well (AUC 0.932).

**Strengths.**
1. A clear, practically important problem: self-graded causal recourse is circular, and the paper measures how much.
2. Unusual rigour: pre-registration with hashed protocols, all failures in the denominator, Holm-corrected paired tests, 10 seeds, and honest reporting of two failed hypotheses.
3. The certificate is simple, method-agnostic and stated with appropriate care (Proposition 2 and the "statistical sense only" definition).
4. Related work is thorough and positions the contribution fairly, including concurrent work.
5. Code and a reproduction command are provided.

**Weaknesses.**
1. The certificate's main comparison is against method-side replay, which is constant for most causal-method plans. Please compare with continuous single-model margins, search-ensemble agreement and an equation-only audit ensemble.
2. The need for a held-out audit ensemble is argued but not shown. Please report the bound computed on the search ensemble against the truth.
3. The comparison with the probabilistic baseline changes the graph and the search at once. An expert-graph CAC-R ablation would isolate the contribution of the added edges.
4. All causal and robust baselines are re-implementations, and ROAR is not compared.
5. Calibration intervals ignore clustering of plans within applicants and worlds.
6. Runtime is not reported.
7. Minor: the abstract exceeds the length limit; notation clashes in Proposition 2 (M′); two section cross-references point to IV-C instead of V-D; the Acknowledgment contains a placeholder; Fig. 5 text is too small; the opening Related Work paragraph cites an unusually long list of works.

**Recommendation: Reject (updates required before resubmission).** The contribution is sound and relevant, and the requested analyses use existing runs or one additional ablation. With weaknesses 1 to 3 addressed I would expect to recommend acceptance.

---

## 6. Prioritised fix list

Before submission (cheap; avoids administrative or credibility hits):
1. EARLIER #1: fill the AI tool name and version in the Acknowledgment.
2. EARLIER #2: replace the abstract with the 247-word version in CAC_revised_paper_review.md; after N1 is done, update the AUC comparison in it.
3. NEW A1: add author photos to the biographies if your template's instructions ask for them (the IEEE Access template instructions say "Author photographs should be included with the author biographies").
4. EARLIER #4: confirm authorship.
5. EARLIER #3: trim the origins paragraph to the papers you actually read.
6. NEW A3: if any earlier version was rejected by IEEE Access, prepare the "list of updates" document.

Most likely to change the decision (new analyses, all exploratory):
7. NEW N1: stronger comparators for the certificate in Table 12 (no new search runs).
8. NEW N2: search-ensemble bound vs audit-ensemble bound against the truth (no new search runs).
9. NEW N3: expert-graph CAC-R ablation (one new set of twin-world runs), or soften the claim and name the confound.

Quick text fixes that pre-empt reviewer comments:
10. NEW N4: one sentence in VI-B on re-implemented baselines and the missing ROAR-style baseline (or run E3).
11. NEW N5: clustered intervals in Table 11, or a one-line caveat.
12. NEW N6: wall-clock time and hardware.
13. NEW N7: ceiling effect on three real datasets, in VI-C.
14. NEW N8: state what Q conditions on, in Proposition 2.
15. NEW N9: one sentence on how to use the bound in practice.
16. EARLIER #5 to #16 from the earlier review (cross-references, notation, MINT shorthand, wording, reference details).
17. NEW A2 grammar: run the IEEE grammar checker, and change "CAC-R decisively defeats MINT" (V-I) to "CAC-R clearly outperforms MINT-style", "Proposal validity is a bad proxy" (VII) to "Proposal validity is a poor proxy", and "The process of recourse may lose its validity when the classifier itself is changed" (II-C) to "Recourse may become invalid when the classifier changes".

---

## 7. Sources

- IEEE Access, Reviewer guidelines: https://ieeeaccess.ieee.org/reviewers/reviewer-guidelines/
- IEEE Access, Reviewer information (PDF, Sept. 2025): https://ieeeaccess.ieee.org/wp-content/uploads/2025/09/Reviewer-Information.pdf
- IEEE Access, Stages of peer review: https://ieeeaccess.ieee.org/authors/stages-of-peer-review/
- IEEE Access, Rapid peer review: https://ieeeaccess.ieee.org/about/rapid-peer-review/
- IEEE Access, Preparing your article: https://ieeeaccess.ieee.org/authors/preparing-your-article/
- IEEE Access, Submission checklist (PDF, Sept. 2025): https://ieeeaccess.ieee.org/wp-content/uploads/2025/09/IEEE-Access-Submission-Checklist.pdf
- "Preparation of Papers for IEEE ACCESS" template instructions (hosted copy): https://txt.github.io/se4ai24/access.pdf
- Peeref, author reports on IEEE Access (2023): https://peeref.com/journals/reviews?jid=10017
- Manusights, "How to avoid desk rejection at IEEE Access" (commercial, not official; used only where it matches IEEE's criteria): https://manusights.com/blog/how-to-avoid-desk-rejection-at-ieee-access
- IEEE PES Transactions on Power Delivery, "Responses on paper rejection" (another IEEE journal's editors; background only): https://cmte.ieee.org/tpwrd/?p=764

---

## 8. Passes 3 to 9: more reviewer angles (added 16 Dec 2026)

Same revised main.pdf (18 pages). Each pass took one reviewer's point of view. Only gaps that are not already in sections 3 to 6 are listed. Page numbers are the printed page numbers of the PDF. "Text only" means the fix needs no new run; "existing runs" means it can be computed from saved artifacts; "new run" means new search runs.

### Pass 3: statistician (certificate, Proposition 2, tests)

**S1 (NEW, high). Table 21's "Coverage" is not coverage, and V-K says Proposition 2 "allows" a gap it says nothing about**
- Where: Table 21 caption (p. 16); end of V-K (p. 14).
- Text: "Coverage: share of plans whose agreement group has a true success rate at least its Clopper–Pearson bound." and "which is the gap between the ensemble and the truth that Proposition 2 allows."
- Why a reviewer objects: Proposition 2 bounds θ(a) under Q, the ensemble's own distribution. In a twin world each plan either works or not, so a per-plan bound cannot be checked against a single outcome; what Table 21 reports is group-level calibration. Calling it "coverage" invites the reader to compare 85.9% (Adult, M′ = 20) with the promised 95% and conclude the bound failed. And Proposition 2 does not "allow" a gap with the truth: it is silent about the truth unless the true M is a draw from Q.
- Fix (text only): rename the column "Calibrated share" (or "Group calibration") and define it as group-level; replace the V-K sentence with "This shortfall on Adult lies outside Proposition 2, which says nothing about the truth unless the true M is a draw from Q; it measures how far the twin worlds depart from the ensemble."

**S2 (NEW, medium-high). The pooled AUC mixes methods, so it may partly measure which method made the plan**
- Where: V-F (p. 11), Table 12 (p. 13), Table 17 H6.
- Text: "Among 27,608 promised plans, agreement predicts true success with an AUC of 0.932".
- Why: the pool mixes 7 methods whose true success rates differ widely (MINT-style plans on HELOC mostly fail, DiCE-random plans on Adult almost all work). An AUC over this pool rewards any score that tells methods apart, even one that ranks plans within a method no better than chance. Per-dataset AUCs are given, but not per-method ones.
- Fix (existing runs): add per-method AUC rows (or a column) to Table 12, and the AUC of a "method × dataset base rate" score as a floor. Where a method's plans nearly all succeed (CAC-R on HELOC), say AUC is undefined or uninformative there. If within-method AUC stays well above 0.5, the claim becomes much stronger.

**S3 (NEW, medium). No uncertainty on the AUCs or on their difference**
- Where: Table 12 (p. 13), Table 17 H6.
- Text: "H6 Certificate AUC > single-M AUC (pooled) | yes | 0.932 vs 0.572".
- Why: H6 is a pre-registered hypothesis decided by comparing two point estimates with no interval or test. Plans are clustered by applicant and world (see N5), so a naive DeLong test would also be too narrow.
- Fix (existing runs): report a 95% interval for each AUC and for the difference from the same applicant-cluster bootstrap used in IV-D (resample applicants within worlds, 10,000 resamples). State in Table 17 that H6 was decided on the point estimate, as pre-registered, and give the interval beside it.

**S4 (NEW, medium). Choosing the best-certified plan re-introduces the selection bias the audit ensemble removes**
- Where: V-H and Table 16 (pp. 12–13); also my own suggestion in N9 above.
- Text: Table 16 caption: "the share of applicants whose usable plan works in at least 80% of the 20 audit members, and in all 20".
- Why: Proposition 2 needs the audit members to be independent of how the plan was chosen. If, among an applicant's up to 5 plans, you report or recommend the one with the highest agreement, the audit ensemble has been used for selection, and the selected plan's bound is optimistic (the same argument III-G makes about the search ensemble). Table 16's applicant-level shares are a maximum over plans. N9 in this file suggested ranking plans by the bound; that has the same problem.
- Fix (text only): say in III-G that the bound is valid for a plan fixed before the audit; when a plan is chosen among k by its certificate, use α/k (Bonferroni, so α = 0.01 for k = 5), or report the bound of the method's first plan. Change the N9 fix accordingly. Note in the Table 16 caption that the shares take the best of up to 5 plans.

**S5 (NEW, medium). Five worlds per dataset, but no world-to-world spread**
- Where: IV-D (p. 7), Tables 7–10 (pp. 11–12).
- Text: "In the twin worlds, CAC-R is compared against every other method on Utrue and on first-plan outcomes in the same way, pooling applicants across each dataset's five worlds."
- Why: the twin-world results rest on 5 truths per dataset, and the McNemar tests treat 300 applicants as independent, ignoring that 60 share each world. One unusual world could carry a result (for example MINT-style's 57.0% on HELOC). Seeds get [min, max] in Table 4; worlds get nothing.
- Fix (existing runs): add [min, max] over the 5 worlds for U true and First for MINT-style, CAC and CAC-R in Table 7 (or a short appendix table), and one sentence saying whether every world shows the same ordering.

**S6 (NEW, low). Real-data results come from one train/test split**
- Where: IV-A (p. 7), VI-C (p. 14).
- Why: the 10 seeds vary only the search. The split, the black box and the method-side M are fixed, so the seed intervals understate the variability a reader would care about.
- Fix (text only): one sentence in VI-C: "Seeds vary the search only; the data split, black box and fitted M are fixed, so between-seed spread understates variability across data samples. The twin worlds, which regenerate data, partly address this."

**S7 (NEW, low). The conformal-prediction contrast is worded too strongly**
- Where: II-C (p. 3).
- Text: "Unlike conformal prediction [30], it does not rely on exchangeability with a calibration set; it is an exact binomial bound over sampled models".
- Why: the binomial bound also needs exchangeable (in fact i.i.d.) draws, of models from Q rather than of data points. A statistician will call the contrast misleading.
- Fix (text only): "Like conformal prediction [30] it relies on exchangeable draws, but of structural causal models from Q rather than of data points, and it gives an exact binomial bound for each plan."

### Pass 4: causal-inference reviewer (SCM assumptions, twin worlds)

**C1 (NEW, high). The expert graphs and action rules are never shown or sourced**
- Where: everywhere the method relies on them: III-F, IV-B, IV-C (pp. 5–7), Table 15 (p. 13).
- Text: "Methods see only those rows, the black box, and the expert graph." The paper never says who drew the expert graphs or from what, and never lists their edges, the actionable features, their allowed directions, the cost weights wj or the budget per dataset. Table 15 gives only counts (for example Adult: 10 nodes, 25 edges, 7 actions).
- Why: every causal result depends on these graphs and rules. A causal-inference reviewer cannot judge the twin worlds, the stress worlds or Table 15 without them, and the experiments cannot be reproduced from the paper alone (K5 reproducibility).
- Fix (text only): add an appendix with, per dataset, the expert graph (figure or edge list), where it came from (for example adapted from a named prior paper, or drawn by the authors from domain knowledge, said plainly), and a table of actionable features with direction, step size and cost weight. Mention in IV-A that the appendix exists.

**C2 (NEW, medium). The counterfactual assumption for categorical nodes is not stated**
- Where: III-B step 1 (p. 4).
- Text: "for categorical variables, it is the middle quantile of the observed category under the fitted P(Xj | paj)."
- Why: counterfactuals for categorical variables are not identified from data; picking the midpoint of the category's probability interval is an extra assumption (a monotone or inverse-CDF mechanism with a fixed position inside the interval). A reviewer will also ask whether the twin truth stores categorical noise the same way, since a mismatch would penalise every causal method for reasons unrelated to the graph.
- Fix (text only, optional run): state the assumption in III-B ("we assume a monotone inverse-CDF mechanism and use the interval midpoint"), say how the twin worlds store categorical noise in IV-C item 2, and add one sentence to VI-B. Optional: rerun the twin replay with noise drawn uniformly inside the category interval and report whether U true changes (existing plans, new replay only).

**C3 (NEW, medium). The paper does not engage with [7]'s argument that individual recourse cannot be guaranteed without the true equations**
- Where: VI-A or VI-B (p. 14).
- Why: Karimi et al. [7] state that "it is impossible to guarantee recourse without access to the true structural equations" and propose subpopulation-based (interventional) recourse as one answer. CAC and CAC-R still abduct each applicant's noise under estimated models. A causal reviewer will ask why individual counterfactual recourse is still the right target, and what CAC-R adds.
- Fix (text only): two sentences in VI-A: CAC-R accepts this impossibility and does not claim a guarantee; it replaces it with a measured, ensemble-relative certificate whose agreement with a hidden truth is tested; the subpopulation approach of [7] is a complementary alternative not studied here.
- Source checked: arXiv 2006.06831, abstract and Eqs. (8)–(10) (https://pdf.arxiv.org/pdf/2006.06831).

**C4 (NEW, medium). The twin worlds know the true outcome model, but the paper only checks the classifier**
- Where: IV-C items 3 and 5 (p. 7), Table 7 (p. 11).
- Text: "Outcomes are drawn from a gradient-boosted classifier trained on the real rows." and "Utrue requires the black box to approve that record".
- Why: you already cite König et al. [47] on recourse that improves the true outcome rather than only the prediction. In the twin worlds the true outcome model exists, so you can measure whether plans improve it or only move the black box. A reviewer will ask why this was not reported, and it tells readers whether CAC-R gives real improvement or "gaming".
- Fix (existing runs): for each method, report the mean change in the true outcome probability between the applicant's original record and the true replayed record of the first promised plan (one extra column in Table 7, exploratory). If you prefer not to, add one sentence in VI-B naming this as untested.

**C5 (NEW, low-medium). Table 15's tests are not named**
- Where: Table 15 caption (p. 13), V-G (p. 11).
- Text: "'Supported': edges whose direction is supported by orientation tests. 'CI upheld': conditional independence tests not rejected."
- Fix (text only): name the orientation method and the CI test, the significance level and any multiple-testing correction, in the caption or one sentence in V-G.

**C6 (NEW, low). The edge test can only find linear links and the confounder is mild**
- Where: III-F item 2 (p. 5); IV-C stress worlds (p. 7).
- Text: "missing edges supported by a partial-dependence test ... adding a to a linear regression of b on its expert parents yields an F-test p < 10^−3".
- Why: (a) the test is a linear partial F-test, not a "partial-dependence" test, and cannot find edges that act through non-linear effects, though the equations are trees; (b) in the stress worlds the confounder enters only as correlated noise of two features, which biases the fitted equations but leaves abduction exact if the equations were right.
- Fix (text only): call it a "partial F-test"; add to VI-B item 1 that edge discovery detects linear association only and that the confounder is a mild form.

### Pass 5: experiments and reproducibility

**X1 (NEW, medium-high). It is unclear why baselines fail the action rules when "all baselines apply" them**
- Where: IV-B (p. 6), Table 3 (p. 8).
- Text: "All baselines apply the same set of immutable features, action limit, and direction constraints" but Table 3 shows A = 65.8% for Wachter and 39.0% for DiCE-random on HELOC, and Wachter's 15.4% usability is the headline number.
- Why: a reviewer will ask how a method that applies the rules can break them, and may suspect the 15.4% comes from a scoring choice (for example every tiny change of a continuous feature counting as an action toward the 3-action limit, or the cost budget). Table 1 says Wachter uses "soft penalties", which contradicts "apply".
- Fix (existing runs): say for each baseline whether each rule is a hard filter or a penalty, and add a small table (or a sentence per method on HELOC) breaking A failures down by rule: immutable feature, direction, more than 3 changes, cost over budget.

**X2 (NEW, low-medium). Costs are averaged over different applicants for each method**
- Where: Table 3 caption (p. 8), V-A "Effort and search cost".
- Text: "Cost is the mean effort of the cheapest usable plan over served applicants."
- Why: on HELOC Wachter's cost is averaged over the 15.4% it serves and CAC's over 100%, so the costs are not comparable, and V-A compares them.
- Fix (existing runs): add cost on the applicants served by both methods (pairwise, or for CAC vs MINT-style at least), or say in the caption that costs are not comparable across methods with different U.

**X3 (NEW, low-medium). How the objective weights and margin were chosen is not stated**
- Where: III-E (p. 5), IV-B (p. 6).
- Text: "The weight coefficients are (λv, λc, λf, λp) = (1, 0.6, 0.3, 0.2)." and "margin 0.05".
- Why: a reviewer will ask whether these were tuned, and on what. If they were fixed in the pre-registration, saying so answers the question in one line.
- Fix (text only): "These values were fixed in the pre-registration before any run and were not tuned" (if true), or say how they were chosen and on which data.

**X4 (NEW, low). CAC-R is missing from the real-data benchmark and from Adult in Table 16**
- Where: Tables 3, 4 and 16.
- Why: the main proposed method is not in the pre-registered real-data tables, and Table 16 gives CAC-R for German and HELOC only.
- Fix (text only, or existing runs if Adult was run): one sentence saying CAC-R was designed for the twin-world question and was not part of the pre-registered real-data benchmark, and why Adult is absent from Table 16 (or add the row).

**X5 (NEW, low). Long-term access to code and data**
- Where: Data and code availability (p. 15).
- Why: a GitHub link can change or disappear, and the FICO HELOC data needs registration and may not be redistributable.
- Fix (text only): archive a tagged release with a DOI (for example Zenodo) and cite it; say how readers obtain HELOC.

### Pass 6: related-work reviewer

**R1 (NEW, medium-high). [7] already scores each plan by a lower-confidence-bound-style quantity; the novelty sentence and Table 1 should say how yours differs**
- Where: Introduction, novelty sentence (p. 2); Table 1 row "Karimi et al. (probabilistic)" (p. 3); II-D (p. 3).
- Text: "To our knowledge, no prior work attaches to each recourse plan a statistical certificate of validity under uncertainty about the structural causal model itself, computed on models held out from the search".
- Why: in [7], Eqs. (8) and (9), a plan must satisfy E[h] ≥ 0.5 + γ_LCB·√Var[h] under the posterior over equations, which is a per-plan lower-confidence-bound on validity under causal-model uncertainty. Your claim is still true (theirs is a mean-minus-γ·sd heuristic on the same posterior used for search, not a held-out exact binomial bound with a stated coverage), but a reviewer who knows [7] will read the sentence as overlooking it.
- Fix (text only): add to II-B: "Karimi et al. [7] already require a lower confidence bound E[h] − γ·sd[h] on validity under their posterior; this bound is computed on the same posterior used to search and has no stated coverage. Our certificate differs in being an exact binomial bound, computed on models held out from the search, for the plans of any method." Keep the novelty sentence as is.
- Source checked: https://pdf.arxiv.org/pdf/2006.06831 (Eqs. 8–9; γ_LCB = 2 and 2.5 in their experiments).

(S7 above, the conformal-prediction wording, also belongs to this pass.) Nothing else new: the references and positioning were checked in the earlier novelty review.

### Pass 7: writing and presentation

**P1 (NEW, low-medium). Fig. 4(a) cannot be read**
- Where: Fig. 4(a) (p. 10).
- Why: Random, Wachter and DiCE-random use almost the same pale colour, and CAC and CAC-D use the same mid blue, so the bars cannot be matched to the legend, in colour or in print.
- Fix (text only, re-plot): use distinct colours or hatching per method, or label bars directly.

**P2 (NEW, low). "Clopper--Pearson" in the Fig. 4(b) legend**
- Fix: use an en dash (or "Clopper-Pearson") in the plotting script's legend label.

**P3 (NEW, low). A sentence in IV-B item 6 contradicts the next one**
- Text: "An ensemble of M Ms, trained on that graph by means of bootstrapping, represents their Gaussian-process posterior." followed by "Prob. approximates ... with a bootstrap ensemble over a fixed graph rather than its original Gaussian-process posterior".
- Fix: "An ensemble of M Ms, trained on that graph by bootstrapping, stands in for the Gaussian-process posterior of [7]."

**P4 (NEW, low). Proposition 1 and the fidelity check use different norms**
- Where: Proposition 1 (p. 4–5), Eq. (6) (p. 4).
- Text: "Let ∥·∥ be the range-scaled L1 norm" while F uses max_j |z_j − x̃_j|/s_j (an L∞ norm), and the text then calls ∥x̃ − z∥ "the state-fidelity gap".
- Fix: either state Proposition 1 with the range-scaled L∞ norm (the proof is the same with L the Lipschitz constant for that norm), or stop calling the L1 quantity the state-fidelity gap.

### Pass 8: skeptical reviewer (overclaims)

**O1 (NEW, high). The real-data headline grades CAC with its own model, the circularity the paper criticises**
- Where: abstract ("whereas CAC reaches 100.0% usability"), Fig. 3 caption ("only the causal methods serve everyone"), V-A (p. 8), VII ("whereas CAC serves all applicants across all 10 seed trials", p. 14).
- Why: on real data every method's R is computed by replay through the same estimated M that CAC searched with. CAC chose its plans to pass that M; the point methods did not. V-B admits this for CAC vs MINT ("both are judged by the same M they searched with"), but the same holds for CAC vs the point methods. A skeptical reviewer will turn the paper's main argument against its main real-data claim.
- Fix (text only): add "under the estimated M" to each of these sentences, add one sentence in V-A ("CAC's 100.0% is graded by the M it searched with; Section V-D tests it against a hidden truth"), and in the abstract and conclusion pair the real-data number with the twin-world one (HELOC: CAC 96.0% true usability vs Wachter 19.0%, Table 7), which is the non-circular evidence.

**O2 (NEW, medium-high). The conclusion says the bound "held against the hidden truth"; Table 21 shows it did not on Adult**
- Where: VII (p. 15).
- Text: "attaches a certificate whose ensemble-relative bound also held against the hidden truth in our twin worlds."
- Why: Table 21 shows that on Adult only 85.9% of plans are in agreement groups whose true rate reaches the bound (M′ = 20). The pooled bins in Table 11 hide this. A reviewer who reads Table 21 will see the conclusion as an overclaim.
- Fix (text only): "whose ensemble-relative bound was conservative for every pooled agreement group in our twin worlds, though not for all groups on Adult (Table 21)."

**O3 (NEW, medium). "Outperforms every causal alternative when causal structure matters" is not true against Prob. on Adult**
- Where: VII (p. 15).
- Why: on Adult (where causal structure matters, per MINT's 67.3%), CAC-R and Prob. are statistically indistinguishable (98.7% vs 96.0%, Holm p = 0.229, Table 9), and Prob. plans are cheaper.
- Fix (text only): "outperforms every single-model causal method, and the equation-only ensemble on HELOC".

**O4 (NEW, medium). Judging CAC-R on real data by the certificate is partly circular**
- Where: V-H (p. 12), Table 16.
- Text: "running CAC-R on those real applicants boosts that share to 93.8%."
- Why: the audit members are held out, but they are drawn from the same procedure Q that CAC-R searches over. CAC-R is built to succeed across draws from Q, so a high certificate is expected; the held-out design removes member-level selection bias (N2) but not this model-class circularity. Only the twin worlds test it against something outside Q.
- Fix (text only): add after that sentence: "Because CAC-R searches over draws from the same procedure, this is expected and is not independent evidence; the twin worlds provide that."

**O5 (NEW, medium-low). The pre-registration is self-held**
- Where: IV opening paragraph (p. 6); contribution 3 (p. 2).
- Text: "SHA-256 hashes of both were recorded at the start of every run".
- Why: hashes kept in your own repository do not prove when the documents were written, because history can be rewritten. A skeptical reviewer may discount the pre-registration claim, which is one of the paper's strengths.
- Fix (text only): if the documents were committed and pushed before the runs, give the commit hash and date; otherwise say plainly "internally pre-registered; documents, hashes and commit history are in the release" so no one feels misled. Don't post them to a public registry now and imply they were there earlier.

**O6 (NEW, low). Smaller overstatements**
- V-G (p. 11): "Three additional checks confirm the twin-world findings." Adult is an exception at the plan level (MINT 83.3% vs CAC 72.6%), as the section itself says. Use "are consistent with".
- V-E (p. 10): "The benefit of CAC-R thus does not hinge on how the original truth was built". Stress worlds are 5 per dataset and exploratory. Use "does not appear to hinge".
- Title: "Certified" can be read as a formal guarantee. The paper defines it statistically in III-G, which is enough for most reviewers; if a reviewer objects, "Ensemble-Certified" or "Statistically Certified" are drop-in changes.

### Pass 9: consistency sweep (nothing new of substance)

I rechecked the numbers that the new items rely on: Table 11 plan counts sum to 27,608 and its weighted true rate is 81.5% (matches Table 12); Table 12 "Full" counts match Table 21 percentages for every dataset; the maximum bounds 0.741, 0.861 and 0.928 are correct for M′ = 10, 20, 40; the exact McNemar p-values I checked (German Wachter 12/0 → 0.002; HELOC CAC-R vs CAC 12/0 → 9.77×10⁻⁴; Prob. HELOC 25/0 → 1.79×10⁻⁷; Diabetes Random 4/0 → 0.625) match the stated Holm corrections. This pass found no new gap, so I stopped here.

### Priority order for the new items

Fix first (text or existing runs; each removes a likely reviewer objection):
1. O1: qualify the real-data headline as graded under the estimated M, and pair it with the twin-world number.
2. C1: appendix with the expert graphs, their source, and the action rules.
3. R1: one sentence on [7]'s lower-confidence-bound constraint and how the certificate differs.
4. S1 and O2: rename "Coverage", fix the "Proposition 2 allows" sentence and the conclusion.
5. S2 and S3: per-method AUC and bootstrap intervals for the AUCs (existing runs; do these together with N1).
6. X1: say how each baseline enforces the rules and break down A failures on HELOC.

Then:
7. S4 (and correct N9), S5, C2, C3, C4, O3, O4, O5.
8. X2, X3, X4, X5, C5, C6, S6, S7, P1 to P4, O6.

### Sources for this section
- Karimi, von Kügelgen, Schölkopf and Valera, "Algorithmic recourse under imperfect causal knowledge: a probabilistic approach", NeurIPS 2020: https://pdf.arxiv.org/pdf/2006.06831 and https://proceedings.neurips.cc/paper/2020/hash/02a3c7fb3f489288ae6942498498db20-Abstract.html

---

## 9. Final pass: hostile reviewer (added 16 Dec 2026)

Same revised main.pdf. This pass tried to break the paper's main claims, and lists only gaps that are not already in sections 3 to 8 or in CAC_gap_fixes_orchestration.md. Each fix is written so Claude Code can do it inside the gap-fix file's framework. That means after its Step 0, with its adapter, `common.py`, macro files and the `summary.json` flags. It uses the same rules: no hand-typed numbers, exploratory labels and one commit per item (`GF-F<n>: ...`). Page numbers are the printed page numbers.

**Decision after this pass: unchanged.** The first decision is still most likely "Reject (updates required)", then Accept after one resubmission. Two of the new gaps (F1, F2) attack the twin-world evidence that carries the paper. If they are left open, they make that first outcome more likely. If they are fixed along with the gap-fix file, a first-round Accept stays realistic.

### F1 (NEW, high). The certificate is only checked in the worlds built like its own ensemble

- **Where:**
  - Table 11 caption (p. 12): "Certificate calibration over all promised plans of all methods in the twin worlds."
  - Tables 12 and 21; V-F.
  - VI-B item 1 (p. 14): "the stress worlds, which draw added edges at random, are our check on this."
- **What a reviewer finds:** the calibration pool covers the original twin worlds only. Its counts show this: 10,109 + 9,500 + 7,999 = 27,608, at most 7 methods × 300 applicants × 5 plans per dataset, and no Prob. plans. VI-B item 1 admits that the original worlds may favour CAC-R, because the truth's extra edges are picked by a test like the one CAC-R's ensemble uses, and the truth's equations come from the same tree family as the ensemble's. The stress worlds are offered as the check, but the paper uses them only for usability, never for the certificate. So the paper's main contribution, the certificate, is validated only where the truth looks most like the ensemble. That is exactly the case where Proposition 2's second condition is closest to true.
- **Why it can cause a reject:** a reviewer can say "the certificate tracks the truth only when the truth is drawn the way the ensemble is drawn", and the paper has no number that answers it.
- **Fix (saved stress-world plans; one more replay pass, no new search):**
  1. Run B1's `replay_scores.py` on the stress worlds by adding `--kind` (default `original`) and passing it to `score_world`. For stress plans, `load_promised_plans(ds, seed, "stress")` may have no saved `audit_K` or `own_R`. When a column is missing, fill it with -1, skip that half of the assertion, and print a note. Output: `plan_scores_<ds>_stress_<seed>.parquet`, then `plan_scores_stress.parquet`. Include Prob.'s stress plans if they are saved.
  2. In `tables.py`, build `tab:gf-stresscal` (appendix) with Table 12's columns, for the stress worlds: `Dataset & Plans & True (\%) & AUC ens. [95\% CI] & AUC single & Brier ens. & Brier single & Full & True (full) & Bound`. AUCs and Brier come from `auc` and `brier`, the CI from `cluster_boot`, and Bound from `cp_lower(20, 20)`. Add one column with the group-calibration share (`calib_share` over K groups, under the name A4 gave that column).
  3. Macros (in `MORE`): `GFStressAucPooled`, `GFStressAucLo`, `GFStressAucHi`, `GFStressAucSingle`, `GFStressTrueFull` (pooled true rate of plans with K = 20, `pct`), `GFStressCalib` (pooled group-calibration share, `pct`), `GFStressPlans`.
  4. Flag `flag(stress_full_ok=bool(true_full_pooled >= cp_lower([20], 20)[0]))`.
  5. Text, V-F, after Table 12's paragraph (and after D1/D2 if they are done):
     ```latex
     The stress worlds test the certificate where the truth is built unlike the ensemble, with random added edges, polynomial equations and a hidden confounder. There the certificate's pooled AUC is \GFStressAucPooled{} [\GFStressAucLo, \GFStressAucHi], against \GFStressAucSingle{} for single-model replay, and plans that work in all 20 audit members truly work \GFStressTrueFull\% of the time (Table~\ref{tab:gf-stresscal}).
     ```
     If `stress_full_ok` is false, append: ` This is below their bound, so in these worlds the bound is not conservative for fully certified plans.`
  6. VI-B item 1: replace `the stress worlds, which draw added edges at random, are our check on this.` with `the stress worlds, which draw added edges at random and use another equation family, are our check on this, for usability (Table~\ref{TAB10}) and for the certificate (Table~\ref{tab:gf-stresscal}).`
  7. Table 11's caption: after `in the twin worlds` insert ` (original worlds; the stress worlds are in Table~\ref{tab:gf-stresscal})`.
- **Acceptance:**
  - Re-running the original worlds still gives 27,608 plans.
  - The stress plan count per dataset is at most 8 methods × 300 × 5.
  - Each method's U true, recomputed from its stress plans, matches Table 10.

### F2 (NEW, medium-high). CAC and CAC-R get a safety margin; MINT-style and Prob. don't

- **Where:**
  - III-E (p. 5): "where q = τ + 0.05 adds a margin above the threshold".
  - V-D (p. 9): "CAC retains more applicants due to its margin and plausibility terms".
  - IV-B items 5 and 6 (p. 6–7): MINT-style and Prob. accept the cheapest plan that "passes approval", that is, p+ ≥ τ.
- **What a reviewer finds:** the paper explains MINT-style's collapse under the truth (57.0% on HELOC) by its plans "just clearing the threshold", and credits part of CAC's survival to its margin. Yet the two cost-ordered baselines are run with no margin. A reviewer will ask the obvious question: is the ensemble needed at all, or would MINT-style or Prob. with the same 0.05 margin do as well? This is the cheapest possible robustness baseline, and it is missing. The CAC-R vs Prob. gap on HELOC (Table 9) could partly be this margin.
- **Why it can cause a reject:** it is a confound in the comparison that carries contribution 1, and it needs only a cheap run to close.
- **Fix (new run; cheap, because cost-ordered enumeration takes about 7,000 queries per applicant):**
  1. Check first: `grep -rn "margin\|tau *+\|0\.05" <MINT-style and Prob. code> | head`. If Prob. already applies q, say so in the report and run only MINT-style.
  2. Add a parameter `margin` (default 0, today's behaviour) to MINT-style and Prob. With `margin=m`, every approval check the method makes uses p+ ≥ τ + m: its own replay, and, for Prob., each member's vote. This is at least as strict as CAC-R, which applies q only in its objective, so it favours the baselines. Write that sentence in the caption.
  3. Register `mint_m05`, `mint_m10` and `prob_m05`. Use the same grids, seeds and applicants. Prob. uses the same M and δ. Regression check: `margin=0` reproduces the saved MINT-style and Prob. plans for Adult world 0, first 5 applicants.
  4. Run them on the original twin worlds, plus `mint_m05` and `prob_m05` on the stress worlds, in the background, resumable per world. Evaluate with TWIN_EVAL_FN.
  5. Tests: McNemar with Holm correction (MCNEMAR_FN, HOLM_FN), per dataset, pooled over the five worlds as in Table 8, for CAC-R vs `mint_m05` and CAC-R vs `prob_m05`, on U true and First. Holm runs over this table's family.
  6. Table `tab:gf-margin`, placed in the main text after Table 9 if pages allow, otherwise in the appendix.
     - Rows: MINT-style, MINT-style +0.05, MINT-style +0.10, Prob., Prob. +0.05, CAC, CAC-R.
     - Columns, per dataset: U true, First, Cost (original worlds), then one column for stress U true.
     - Lower part: the test rows (`Comparison & Dataset & Metric & $\Delta$ (pts) & $p$ (Holm)`).
     - Caption ends `Exploratory, not pre-registered.`
  7. Macros (`runs`): `GFMarMintHelocU`, `GFMarProbHelocU`, `GFMarProbHelocFirst`, `GFMarCacrProbHelocP` (U true, Holm p), `GFMarCacrProbHelocFirstP`.
  8. Flag `flag(margin_closes_gap=...)`. It is true when CAC-R vs `prob_m05` on HELOC is not significant for either U true or First.
  9. Text, V-E, after the Table 9 paragraph:
     - If `margin_closes_gap` is false:
       ```latex
       A safety margin alone does not explain the gap: with the same margin of 0.05 applied to every check, Prob. truly serves \GFMarProbHelocU\% of HELOC applicants and its first plan works for \GFMarProbHelocFirst\%, still below CAC-R ($p=\GFMarCacrProbHelocP$ and $p=\GFMarCacrProbHelocFirstP$; Table~\ref{tab:gf-margin}).
       ```
     - If true:
       ```latex
       Much of CAC-R's advantage over Prob. on HELOC comes from its safety margin: with the same margin of 0.05 applied to every check, Prob. truly serves \GFMarProbHelocU\% of HELOC applicants and its first plan works for \GFMarProbHelocFirst\%, no longer significantly below CAC-R (Table~\ref{tab:gf-margin}). What CAC-R adds over a margin is the certificate.
       ```
       In this case, also check the abstract and conclusion for any claim that the ensemble beats every causal alternative, and list them in the report. Don't rewrite those claims without the human.
- **Acceptance:** the `margin=0` rows equal Table 7's MINT-style and Table 9's Prob. values.

### F3 (NEW, medium). Proposition 1 assumes a Lipschitz classifier, but every black box in the paper is XGBoost

- **Where:** III-D (p. 4): "suppose p+ is L-Lipschitz on the segment between a proposal z and its replayed record".
- **What a reviewer finds:** a tree ensemble's p+ is piecewise constant. It jumps at split points, so on any segment that crosses a split no finite L exists. The paper's only theory result is then vacuous for its own classifiers. VI-C even says "Tree-based classifiers produce flat loss surfaces".
- **Fix (text only; apply after A24, keeping whatever norm A24 chose):** replace the statement and proof of Proposition 1 with:
  ```latex
  \emph{Proposition 1 (Validity gap):} For a proposal $z$ and its replayed record $\tilde{x}=T_{\SCM}(x,a)$, let $\omega_z(r)=\sup\{\,|p^{+}(y)-p^{+}(z)| : \|y-z\|\le r\}$ be the largest change of $p^{+}$ within distance $r$ of $z$. If $p^{+}(z)-\tau>\omega_z(\|\tilde{x}-z\|)$, then $R(x,a)=1$. Hence, over any set of proposals,
  \[
  \Pr[V=1,R=0]\le \Pr\big[\,0\le p^{+}(z)-\tau\le \omega_z(\|\tilde{x}-z\|)\,\big].
  \]
  \emph{Proof:} $p^{+}(\tilde{x})\ge p^{+}(z)-\omega_z(\|\tilde{x}-z\|)>\tau$. \hfill$\square$\\
  If $p^{+}$ is $L$-Lipschitz, $\omega_z(r)\le Lr$. Tree ensembles such as XGBoost are piecewise constant and not Lipschitz, but $\omega_z$ is still defined and grows with the distance, so the statement applies to the black boxes used here.
  ```
  Keep the paragraph after the proof (`This gap stems from two factors…`) as it is.

### F4 (NEW, medium). Twin-world p-values treat 300 applicants as independent, but they come from only 5 worlds

- **Where:**
  - IV-D (p. 7): "In the twin worlds, CAC-R is compared against every other method on Utrue and on first-plan outcomes in the same way, pooling applicants across each dataset's five worlds."
  - Table 8 (p-values down to 8.49×10⁻⁷³).
- **What a reviewer finds:** pooled McNemar tests are valid only for these particular generated worlds, treated as fixed. The claim is about twin worlds in general, though, and the world is the unit that varies. A statistician will say the tiny p-values overstate the evidence when there are only 5 worlds per dataset.
- **Fix (existing runs; text plus one statistic, done together with B6):**
  1. In `tables.py` (B6 section), for CAC-R against each other method in Table 8, count the 15 original dataset-worlds where CAC-R's U true is above the other method's (`w`), below it (`l`) and tied (`t`). Compute a two-sided exact sign test with `scipy.stats.binomtest(w, w + l, 0.5).pvalue` when `w + l > 0`.
  2. Macros (`MORE`): `GFSignCacW`, `GFSignCacL`, `GFSignCacT`, `GFSignCacP` (via `A.fmt_p`) for CAC-R vs CAC, and the same for Prob. if saved (`GFSignProb...`). Add `GFSignMinP`, the smallest p a sign test can reach over 15 worlds, `A.fmt_p(2 * 0.5 ** 15)`.
  3. IV-D, after the quoted sentence, add:
     ```latex
     These tests treat the generated worlds as fixed, so their $p$-values describe these worlds; across worlds, which are few, we report how often CAC-R is ahead (Table~\ref{tab:gf-worlds}).
     ```
  4. V-D, after D3's sentence:
     ```latex
     At the level of worlds, CAC-R's U~true is above CAC's in \GFSignCacW{} of the 15 dataset-worlds, below in \GFSignCacL{} and tied in \GFSignCacT{} (two-sided sign test $p=\GFSignCacP$).
     ```

### F5 (NEW, low-medium). The δ rule in CAC-R's objective is undefined at δ = 0 and doesn't match its acceptance rule

- **Where:** III-F (p. 5): "A plan is accepted only when the black box approves its replayed record in at least ⌈(1 − δ)M⌉ members, and the validity term of (9) uses the ⌊δM⌋-th lowest p+ across members".
- **What a reviewer finds:**
  - At δ = 0, which Table 20 runs, the "0-th lowest" value doesn't exist.
  - At δ = 0.1 and M = 10, the "1st lowest" is the minimum. The objective then pushes all 10 members above q, while acceptance allows one member to fail.
- **Fix (text from code):** read the CAC-R objective (`grep -rn "delta\|δ\|sort\|partition\|quantile" <CAC-R code> | head`).
  - If the code takes 0-based index ⌊δM⌋ of the sorted values (the usual case), replace the clause with `the validity term of (9) uses the $(\lfloor \delta M\rfloor+1)$-th lowest $p^{+}$ across members (the lowest when $\delta=0$), so it tolerates the same $\lfloor \delta M\rfloor$ failing members as the acceptance rule`.
  - If the code does something else, describe exactly what it does in one clause and add `% TODO(human): check the δ wording`.

### F6 (NEW, low-medium). Two of the five "held" hypotheses set low bars

- **Where:** V-I (p. 12) and Table 17: H6 "Certificate AUC > single-M AUC (pooled)", H7 "Fully certified plans: true rate ≥ mean bound".
- **What a reviewer finds:**
  - H6's comparator is nearly constant for causal methods' plans (N1).
  - H7 is one-sided: any looser bound, even 0, also passes it. A skeptical reviewer will discount "five of seven held".
- **Fix (text plus one macro):**
  1. In `existing_numbers.py`, add `GFHSevenSlack` = pooled true rate of fully certified plans minus the bound, in percentage points, read from the Table 12 artifact. This is 99.1 − 86.1, but it must come from the artifact, never typed.
  2. V-I, after `Five of them held, while the remaining two failed, and both failures carry valuable lessons.` add:
     ```latex
     Two of the hypotheses that held set low bars. H6 compares the certificate with single-model replay, which is nearly constant for plans of causal methods; Section~V-F adds stronger comparators. H7 would also hold for a looser bound; fully certified plans exceed their bound by \GFHSevenSlack{} points, the slack left by an audit ensemble of 20.
     ```
     If B2 was not done, drop the clause `Section~V-F adds stronger comparators`.

### F7 (NEW, low). The claim that CAC-R survives a retrained black box is not tested

- **Where:** V-D (p. 9): "Its plans also survive a retrained black box more frequently (Ushift 94.3% on HELOC versus 87.3% for CAC and 45.7% for MINT)."
- **What a reviewer finds:** every other comparison in V-D has a Holm-corrected test. This one has none.
- **Fix (existing runs):**
  1. Add `U_shift` to `load_applicant_outcomes`.
  2. In `tables.py`, run McNemar on HELOC (pooled worlds) for CAC-R vs CAC and CAC-R vs MINT-style on U shift, with Holm over these two.
  3. Macros `GFShiftCacP` and `GFShiftMintP`.
  4. Append to the sentence, before its full stop: ` (Holm $p=\GFShiftCacP$ and $p=\GFShiftMintP$)`.
  5. If CAC-R vs CAC is not significant, change `survive a retrained black box more frequently` to `survive a retrained black box at least as often, and significantly more often than MINT's`, and only keep the MINT part if that test is significant.

### F8 (NEW, low). As defined, the budget can never bind

- **Where:**
  - III-E (p. 5): "and B normalizes the most expensive permitted plan to 1".
  - (5): "C(x, a) ≤ 1"; III-C: "and cost within budget".
- **What a reviewer finds:** if B is the cost of the most expensive permitted plan, every permitted plan has C ≤ 1, and the budget part of A is empty.
- **Fix (text from code):** find how B is computed (`grep -rn "budget\|normaliz" <cost code> | head`) and check B8's `Budget` column.
  - If B is the cost of the most expensive plan on the grids: in III-C, after `and cost within budget`, add `(this binds only for plans that leave the grids, which only point-based methods can propose)`.
  - If B is something else, replace `and B normalizes the most expensive permitted plan to 1` with one accurate clause from the code.
  - Don't change (5), which the pre-registration fixes.

### F9 (NEW, low). "Sensitive attributes" in the objective are never named

- **Where:** III-E (p. 5): "H penalizes invalid actions as well as side effects on sensitive attributes that were not altered."
- **What a reviewer finds:** which attributes are sensitive (sex, race, age?) and how much H penalizes them is not stated. Recourse reviewers often also ask whether recourse differs between groups, and Ehyaei et al. [46] is cited for exactly that link.
- **Fix:**
  1. *Text from code.* Read H's definition. Add a `Sensitive` mark to A2's action-rules appendix table, with a `\checkmark` for each sensitive attribute; the generator reads it from the code. In III-E, after the quoted sentence, add `; the sensitive attributes are marked in Appendix~\ref{app:graphs}, and H adds <the penalty as the code defines it, in words> when replay changes one of them.`
  2. *Optional, existing runs, only if Adult has a sex feature:* a small appendix table of U true and First by sex for MINT-style, CAC and CAC-R in the Adult original worlds, with the counts, labelled exploratory. Write no fairness claim in the text beyond `Table~\ref{tab:gf-groups} reports results by sex.`

### F10 (NEW, low). Software versions and data-split seeds are not reported

- **Where:** IV-A and "Data and code availability".
- **What a reviewer finds:** the reproducibility check (K5) cannot be repeated without the versions of XGBoost, scikit-learn and dice-ml, and the seeds for the splits and the Adult subsample.
- **Fix (text from repo):** read the versions from the repo's lock or requirements file, or from run metadata saved in ARTIFACT_DIR, not from the current environment. Read the split and subsample seeds from the data code. Add to IV-A:
  ```latex
  Experiments used Python <x.y>, XGBoost <v>, scikit-learn <v> and dice-ml <v>; the train/test splits and the Adult subsample use seed <s>.
  ```
  Fill each `<...>` from those files, never from memory. Where one isn't recorded, leave `% TODO(human)`.

### F11 (NEW, low-medium; for you, not Claude Code). Check that the code link opens

- **Where:** "Data and code availability" (p. 15): `https://github.com/rishbCLN/cac-blackbox-to-action`.
- **What I found:** I couldn't open the repository from here (blocked both times), so I can't tell whether it is public. A reviewer who checks reproducibility (K5) and finds a dead link or a private repo will count it against the paper.
- **Fix:** before you submit, open the link in a browser where you're logged out of GitHub. If it doesn't open, make the repository public, or give an archived copy (X5) that reviewers can open.

### Priority for this section

1. F1 and F2 first. They protect the twin-world evidence. F1 needs one more replay pass; F2 needs a cheap run. Start F2's runs in the background next to C1.
2. F3 and F4 (text, plus one statistic from B6).
3. F5 to F10, quick text fixes read from code. F11 is yours to check.

Message to paste into Claude Code, after the gap-fix file is done (or during it, once Step 0 has passed):

```
Read section 9 of cac-revision/CAC_ieee_reviewer_passes.md and carry out F1 to F10 in order, inside the framework of cac-revision/CAC_gap_fixes_orchestration.md (same rules, adapter, helpers, macro files and summary.json flags). No internet. Start F2's runs in the background first. Commit after each item as GF-F<n>. Rebuild, run the tests and the hash check at the end, and report in the format of Section 10 of the gap-fix file, adding the F items.
```

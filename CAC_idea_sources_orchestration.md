# Instruction file: credit the sources of the idea (CAC paper)

Paper: "When Valid Counterfactuals Fail as Actions: Certified Causal Recourse Under Model Uncertainty" (Kumar, Karn, Singh, Priyadharsini M; target IEEE Access).

Prepared 16 Dec 2026. This is a **separate, standalone** instruction file. It is run **after** `CAC_paper_revision_orchestration.md` has already been applied, on the already-revised LaTeX source. It does one job only: add a short, honest "where the idea came from" passage, backed by real citations, as the supervisor asked. Every paper below was checked to exist, and every link was opened or its record checked (see Section 9). **Internet access is allowed** for opening the links listed here (see rule 1 in Section 0).

---

## 0. Rules for the agent (read first, follow strictly)

1. **Internet is allowed, for the papers in this file.** You may open, fetch or download any link listed in Sections 3, 4 and 9, for example to read a paper's abstract or to check its title, authors, venue or DOI against the entry here. If a link fails or is blocked, do not hunt for copies elsewhere: keep the citation exactly as written in Sections 3 and 4, and note the failed link in your report. If what a page shows differs from this file (a wrong author, year, page or DOI), use what the publisher's or arXiv's own page shows, and list each such change in your report. Do not use the internet to find or add papers that are not in this file, and do not `pip install` anything.
2. **Use only the citations in this file, exactly as written.** Never invent a paper, an author, a page number, a DOI or a quote. If you think another source is needed, write `% TODO(human): source needed for ...` in the LaTeX and list it in your final report.
3. **Change nothing else in the paper.** Do not touch results, numbers, figures, tables, methods text, Related Work subsections II-A to II-D (other than inserting the paragraph in Section 5.1), the pre-registration documents, or the experiment code. Do not reword anything the first instruction file already changed.
4. **Apply only rows marked `KEEP`** in the Mark column of Section 3. A row marked `DROP`, or left blank (`____`), is not cited by this file. Rows that were already cited by the first file stay cited where they are; this file never removes citations.
5. **If no row is marked KEEP**, do not write the paragraph. Instead put `% TODO(human): mark sources of the idea (KEEP/DROP) in CAC_idea_sources_orchestration.md` at the start of Section II, and say so in your report. Then stop.
6. **LI26 (Li et al., arXiv Nov 2026) can never be a source of the idea.** It appeared after the idea was formed. If anyone marks it KEEP, treat it as DROP here and say so in your report. It stays cited in Related Work as concurrent work, which the first file already did.
7. **Papers are credited by citation, not in the Acknowledgment.** The Acknowledgment thanks people and institutions only (IEEE convention). See Section 6.
8. **BibTeX keys may already exist.** The first file already added many of these entries, and references the draft had from the start ([1], [3], [5], [6] and so on) are already in the .bib under the authors' own keys. Before adding an entry, search the .bib for the DOI, the arXiv number or the exact title. **Add an entry only if it is missing.** If the paper is already there under another key, cite that existing key and do not add a duplicate.
9. Build with `make v2-paper`, run the full test suite, and make one commit (Section 7).

---

## 1. Why this file exists

The supervisor asked the authors to acknowledge where the idea came from: which papers and lines of research led to it. In a paper this is done with a short "origins" paragraph that cites those papers. It must be **true**: a paper should be named as a source only if the authors actually read it, or it actually shaped the idea or the method. That is why every row has a KEEP/DROP mark that a human fills in, and why the agent applies only KEEP rows.

---

## 2. Human step before running this file

Open Section 3 and, for every row, replace `____` with:
- **KEEP**: one of you read it, or it shaped the idea or the method.
- **DROP**: you did not read it, or only found it during the late literature check. It can still be cited elsewhere as related work, just not as a source of the idea.

Optional: write `SHORT` next to the heading of Section 5.2 if you want the two-sentence Introduction version instead of the Related Work paragraph. Write `BOTH` if you want both.

A good honest set is usually 6 to 12 papers. Foundational papers you learned the field from (for example [3], [6], [7], Pearl, Efron, Clopper–Pearson) are fair to keep if you used them.

---

## 3. Source table, grouped by the part of the method each paper connects to

Key column: a name like `[6]` is the draft's own reference number (already in the .bib under the authors' key; find it by title or DOI). A KEY in capitals is defined in Section 4 (add it only if missing). Links were checked by the reviewer; they are for the human, the agent must not open them.

### Group A. Recourse as an action, not a nearby point

| # | Paper (IEEE style) | Key | Link | Why it connects to the idea | Mark |
|---|---|---|---|---|---|
| A1 | S. Wachter, B. Mittelstadt, and C. Russell, "Counterfactual explanations without opening the black box: Automated decisions and the GDPR," *Harvard J. Law Technol.*, vol. 31, no. 2, pp. 841–887, 2018. | [3] | https://arxiv.org/abs/1711.00399 | The original nearby-point counterfactual; the paper's thesis is that such a valid point can fail as an action. | KEEP |
| A2 | B. Ustun, A. Spangher, and Y. Liu, "Actionable recourse in linear classification," in *Proc. Conf. Fairness, Accountability, Transparency (FAT\*)*, 2019, doi: 10.1145/3287560.3287566. | USTUN19 | https://doi.org/10.1145/3287560.3287566 | Introduced "recourse" as something a person can actually do, with immutable and actionable features; the basis of the actionability metric A. | KEEP |
| A3 | R. K. Mothilal, A. Sharma, and C. Tan, "Explaining machine learning classifiers through diverse counterfactual explanations," in *Proc. Conf. Fairness, Accountability, Transparency (FAT\*)*, 2020, pp. 607–617, doi: 10.1145/3351095.3372850. | [5] | https://doi.org/10.1145/3351095.3372850 | DiCE: point-based baseline and the idea of offering several plans per person (mirrored by k = 5). | KEEP |
| A4 | S. Barocas, A. D. Selbst, and M. Raghavan, "The hidden assumptions behind counterfactual explanations and principal reasons," in *Proc. Conf. Fairness, Accountability, Transparency (FAT\*)*, 2020, pp. 80–89, doi: 10.1145/3351095.3372830. | BAROCAS20 | https://doi.org/10.1145/3351095.3372830 | Points out that counterfactuals assume features can be changed independently, which is exactly the gap the twin-world replay tests. | KEEP |
| A5 | S. Venkatasubramanian and M. Alfano, "The philosophical basis of algorithmic recourse," in *Proc. Conf. Fairness, Accountability, Transparency (FAT\*)*, 2020, pp. 284–293, doi: 10.1145/3351095.3372876. | VENKAT20 | https://doi.org/10.1145/3351095.3372876 | Argues recourse must be reliable over time and under change to be worth anything; motivates asking for a guarantee. | KEEP |
| A6 | D. Mahajan, C. Tan, and A. Sharma, "Preserving causal constraints in counterfactual explanations for machine learning classifiers," arXiv:1912.03277, 2019. | MAHAJAN19 | https://arxiv.org/abs/1912.03277 | Early attempt to make counterfactuals respect causal relations between features. | KEEP |
| A7 | A.-H. Karimi, G. Barthe, B. Balle, and I. Valera, "Model-agnostic counterfactual explanations for consequential decisions," in *Proc. 23rd Int. Conf. Artif. Intell. Statist. (AISTATS)*, 2020, pp. 895–905. | KARIMI20MACE | https://arxiv.org/abs/1905.11190 | MACE: counterfactuals with plausibility and actionability constraints for any model; a step toward recourse as constrained action. | KEEP |
| A8 | A.-H. Karimi, B. Schölkopf, and I. Valera, "Algorithmic recourse: From counterfactual explanations to interventions," in *Proc. ACM Conf. Fairness, Accountability, Transparency (FAccT)*, 2021, pp. 353–362, doi: 10.1145/3442188.3445899. | [6] | https://doi.org/10.1145/3442188.3445899 | Recourse as minimal interventions propagated through an SCM (MINT); the formulation CAC, the replay and the MINT-style baseline build on. | KEEP |
| A9 | A.-H. Karimi, G. Barthe, B. Schölkopf, and I. Valera, "A survey of algorithmic recourse: Contrastive explanations and consequential recommendations," *ACM Comput. Surv.*, vol. 55, no. 5, Art. no. 95, 2022, doi: 10.1145/3527848. | [1] | https://doi.org/10.1145/3527848 | Frames recourse as recommendations whose effects depend on how the world responds; framing for "valid point is not a usable action". | KEEP |
| A10 | P. Rasouli and I. C. Yu, "CARE: Coherent actionable recourse based on sound counterfactual explanations," *Int. J. Data Sci. Anal.*, vol. 17, no. 1, pp. 13–38, 2024, doi: 10.1007/s41060-022-00365-6. | [8] | https://doi.org/10.1007/s41060-022-00365-6 | Evolutionary multi-objective search with actionability and coherence; precedent for CAC's evolutionary search. | KEEP |
| A11 | R. Guidotti, "Counterfactual explanations and how to find them: Literature review and benchmarking," *Data Min. Knowl. Discov.*, vol. 38, no. 5, pp. 2770–2824, 2024, doi: 10.1007/s10618-022-00831-6. | [10] | https://doi.org/10.1007/s10618-022-00831-6 | Benchmarks counterfactual methods on properties of the proposal; the joint usability metric U goes beyond these. | KEEP |
| A12 | M. Pawelczyk, S. Bielawski, J. van den Heuvel, T. Richter, and G. Kasneci, "CARLA: A Python library to benchmark algorithmic recourse and counterfactual explanation algorithms," in *Proc. NeurIPS Datasets and Benchmarks Track*, 2021. | CARLA21 | https://arxiv.org/abs/2108.00783 | Standard recourse benchmark; reference point for the benchmark design. | KEEP |

### Group B. The causal model itself is uncertain

| # | Paper (IEEE style) | Key | Link | Why it connects to the idea | Mark |
|---|---|---|---|---|---|
| B1 | J. Pearl, *Causality: Models, Reasoning, and Inference*, 2nd ed. Cambridge, U.K.: Cambridge Univ. Press, 2009, doi: 10.1017/CBO9780511803161. | [26] | https://doi.org/10.1017/CBO9780511803161 | Abduction, action, prediction: the replay procedure used to judge every plan. | KEEP |
| B2 | A.-H. Karimi, J. von Kügelgen, B. Schölkopf, and I. Valera, "Algorithmic recourse under imperfect causal knowledge: A probabilistic approach," in *Adv. Neural Inf. Process. Syst. (NeurIPS)*, vol. 33, 2020, pp. 265–277. | [7] | https://arxiv.org/abs/2006.06831 | Shows recourse cannot be guaranteed without the true equations and plans under equation uncertainty; the direct ancestor of CAC-R. | KEEP |
| B3 | R. Dominguez-Olmedo, A.-H. Karimi, and B. Schölkopf, "On the adversarial robustness of causal algorithmic recourse," in *Proc. 39th Int. Conf. Mach. Learn. (ICML)*, PMLR vol. 162, 2022, pp. 5324–5342. | DOMINGUEZ22 | https://proceedings.mlr.press/v162/dominguez-olmedo22a.html | Minimum-cost causal recourse is fragile; matches the finding that the cheapest MINT-style plan breaks under the truth. | KEEP |
| B4 | B. Efron, "Bootstrap methods: Another look at the jackknife," *Ann. Statist.*, vol. 7, no. 1, pp. 1–26, 1979, doi: 10.1214/aos/1176344552. | [27] | https://doi.org/10.1214/aos/1176344552 | The bootstrap itself, used to build both SCM ensembles. | KEEP |
| B5 | N. Friedman, M. Goldszmidt, and A. Wyner, "Data analysis with Bayesian networks: A bootstrap approach," in *Proc. 15th Conf. Uncertainty Artif. Intell. (UAI)*, 1999, pp. 196–205. | FRIEDMAN99 | https://ai.stanford.edu/~nir/Abstracts/FGW2.html | Bootstrapping to express uncertainty about graph structure; precedent for CAC-R's data-supported added edges. | KEEP |
| B6 | M. A. Li, J. Sinnott, M. Kohandel, and A.-H. Karimi, "Robust recourse under causal graph ambiguity," arXiv:2611.34723, Nov. 2026. | LI26 | https://arxiv.org/abs/2611.34723 | Concurrent work on recourse across candidate graphs. **Concurrent, so never a source of the idea.** | DROP (fixed) |

### Group C. Guarantees that a plan stays valid when the model changes (the certificate)

| # | Paper (IEEE style) | Key | Link | Why it connects to the idea | Mark |
|---|---|---|---|---|---|
| C1 | C. J. Clopper and E. S. Pearson, "The use of confidence or fiducial limits illustrated in the case of the binomial," *Biometrika*, vol. 26, no. 4, pp. 404–413, 1934, doi: 10.1093/biomet/26.4.404. | [24] | https://doi.org/10.1093/biomet/26.4.404 | The exact one-sided binomial bound used as the certificate. | KEEP |
| C2 | M. Pawelczyk, K. Broelemann, and G. Kasneci, "On counterfactual explanations under predictive multiplicity," in *Proc. 36th Conf. Uncertainty Artif. Intell. (UAI)*, 2020, pp. 809–818. | PAWELCZYK20 | https://arxiv.org/abs/2006.13132 | Shows a counterfactual can be valid for one model and invalid for an equally good one; the root of "check the plan against many models". | KEEP |
| C3 | K. Rawal, E. Kamar, and H. Lakkaraju, "Algorithmic recourse in the wild: Understanding the impact of data and model shifts," arXiv:2012.11788, 2020. | RAWAL20 | https://arxiv.org/abs/2012.11788 | Shows recourse given today often becomes invalid after the model is updated. | KEEP |
| C4 | S. Upadhyay, S. Joshi, and H. Lakkaraju, "Towards robust and reliable algorithmic recourse," in *Adv. Neural Inf. Process. Syst. (NeurIPS)*, vol. 34, 2021, pp. 16926–16937. | UPADHYAY21 | https://proceedings.neurips.cc/paper/2021/hash/8ccfb1140664a5fa63177fb6e07352f0-Abstract.html | ROAR: recourse robust to bounded model shifts. | KEEP |
| C5 | F. Hamman, E. Noorani, S. Mishra, D. Magazzeni, and S. Dutta, "Robust counterfactual explanations for neural networks with probabilistic guarantees," in *Proc. 40th Int. Conf. Mach. Learn. (ICML)*, PMLR vol. 202, 2023, pp. 12351–12367. | HAMMAN23 | https://proceedings.mlr.press/v202/hamman23a.html | High-probability validity under model change. | KEEP |
| C6 | M. Pawelczyk, T. Datta, J. van den Heuvel, G. Kasneci, and H. Lakkaraju, "Probabilistically robust recourse: Navigating the trade-offs between costs and robustness in algorithmic recourse," in *Proc. Int. Conf. Learn. Represent. (ICLR)*, 2023. | PAWELCZYK23 | https://mlanthology.org/iclr/2023/pawelczyk2023iclr-probabilistically | PROBE: a user-set target invalidation rate; the idea of stating validity as a probability. | KEEP |
| C7 | L. Marzari, F. Leofante, F. Cicalese, and A. Farinelli, "Rigorous probabilistic guarantees for robust counterfactual explanations," in *Proc. 27th Eur. Conf. Artif. Intell. (ECAI)*, 2024, pp. 1059–1066, doi: 10.3233/FAIA240597. | MARZARI24 | https://doi.org/10.3233/FAIA240597 | Sampling-based probabilistic certification of counterfactual robustness. | KEEP |
| C8 | L. Marzari, F. Leofante, F. Cicalese, and A. Farinelli, "Probabilistically robust counterfactual explanations under model changes," *Artif. Intell.*, vol. 351, 2026, doi: 10.1016/j.artint.2025.104459. | [19] | https://doi.org/10.1016/j.artint.2025.104459 | Journal version of C7; already cited. | KEEP |
| C9 | I. Stępka, J. Stefanowski, and M. Lango, "Counterfactual explanations with probabilistic guarantees on their robustness to model change," in *Proc. 31st ACM SIGKDD Conf. Knowl. Discov. Data Min. (KDD) V.1*, 2025, pp. 1277–1288, doi: 10.1145/3690624.3709300. | STEPKA25 | https://doi.org/10.1145/3690624.3709300 | BetaRCE: lower bound on validity from sampled retrained models; the same statistical form as the certificate, for classifier change. | KEEP |
| C10 | J. Jiang, F. Leofante, A. Rago, and F. Toni, "Interval abstractions for robust counterfactual explanations," *Artif. Intell.*, vol. 336, Art. no. 104218, 2024, doi: 10.1016/j.artint.2024.104218. | [9] | https://doi.org/10.1016/j.artint.2024.104218 | Judges a counterfactual against a whole set of models. | KEEP |
| C11 | A. N. Angelopoulos and S. Bates, "Conformal prediction: A gentle introduction," *Found. Trends Mach. Learn.*, vol. 16, no. 4, pp. 494–591, 2023. | [25] | https://arxiv.org/abs/2107.07511 | Held-out calibration; the reason the audit ensemble is kept apart from search. Keep only if it shaped that design (the bound itself is not conformal). | KEEP |

### Group D. Judging methods against a hidden truth (twin worlds)

| # | Paper (IEEE style) | Key | Link | Why it connects to the idea | Mark |
|---|---|---|---|---|---|
| D1 | S. Athey, G. W. Imbens, J. Metzger, and E. Munro, "Using Wasserstein generative adversarial networks for the design of Monte Carlo simulations," *J. Econometrics*, vol. 240, no. 2, Art. no. 105076, 2024, doi: 10.1016/j.jeconom.2020.09.013. | [23] | https://doi.org/10.1016/j.jeconom.2020.09.013 | Simulators fitted to real data give a known truth to evaluate methods against; the model for the twin worlds. | KEEP |
| D2 | B. Neal, C.-W. Huang, and S. Raghupathi, "RealCause: Realistic causal inference benchmarking," arXiv:2011.15007, 2020. | REALCAUSE20 | https://arxiv.org/abs/2011.15007 | Fits generative models to real data so causal methods can be scored against a known ground truth; same idea as a twin world. | KEEP |
| D3 | H. Parikh, C. Varjao, L. Xu, and E. Tchetgen Tchetgen, "Validating causal inference methods," in *Proc. 39th Int. Conf. Mach. Learn. (ICML)*, 2022. | PARIKH22 | https://arxiv.org/abs/2202.04208 | Credence: realistic simulated data, fitted to the real data, for checking causal methods before trusting them. | KEEP |
| D4 | A. Majumdar and I. Valera, "CARMA: A practical framework to generate recommendations for causal algorithmic recourse at scale," in *Proc. ACM Conf. Fairness, Accountability, Transparency (FAccT)*, 2024, pp. 1745–1762, doi: 10.1145/3630106.3659003. | CARMA24 | https://doi.org/10.1145/3630106.3659003 | Evaluates causal recourse against the true SCM in synthetic settings. | KEEP |
| D5 | D. Plečko, C. Wang, and E. Bareinboim, "Causal algorithmic recourse: Foundations and methods," arXiv:2605.11373, May 2026. | PLECKO26 | https://arxiv.org/abs/2605.11373 | Semi-synthetic HELOC for causal recourse. Recent: keep only if read before the twin-world design was fixed. | KEEP |

Totals: 34 rows in 4 groups (A 12, B 6, C 11, D 5). LI26 is fixed DROP, so 33 rows can be marked.

---

## 4. BibTeX (add an entry only if it is missing from the .bib)

Check each entry against the .bib by DOI, arXiv number or exact title before adding (Rule 8). Rows whose key is a draft number like `[6]` are already in the .bib: do not add them, cite the existing key.

### 4.1 Entries new in this file

```bibtex
@inproceedings{BAROCAS20,
  author    = {Barocas, Solon and Selbst, Andrew D. and Raghavan, Manish},
  title     = {The Hidden Assumptions behind Counterfactual Explanations and Principal Reasons},
  booktitle = {Proceedings of the 2020 Conference on Fairness, Accountability, and Transparency (FAT*)},
  pages     = {80--89},
  year      = {2020},
  doi       = {10.1145/3351095.3372830}
}

@inproceedings{VENKAT20,
  author    = {Venkatasubramanian, Suresh and Alfano, Mark},
  title     = {The Philosophical Basis of Algorithmic Recourse},
  booktitle = {Proceedings of the 2020 Conference on Fairness, Accountability, and Transparency (FAT*)},
  pages     = {284--293},
  year      = {2020},
  doi       = {10.1145/3351095.3372876}
}

@misc{MAHAJAN19,
  author        = {Mahajan, Divyat and Tan, Chenhao and Sharma, Amit},
  title         = {Preserving Causal Constraints in Counterfactual Explanations for Machine Learning Classifiers},
  howpublished  = {arXiv:1912.03277},
  year          = {2019},
  eprint        = {1912.03277},
  archivePrefix = {arXiv}
}

@inproceedings{KARIMI20MACE,
  author    = {Karimi, Amir-Hossein and Barthe, Gilles and Balle, Borja and Valera, Isabel},
  title     = {Model-Agnostic Counterfactual Explanations for Consequential Decisions},
  booktitle = {Proceedings of the 23rd International Conference on Artificial Intelligence and Statistics (AISTATS)},
  pages     = {895--905},
  year      = {2020}
}

@inproceedings{PAWELCZYK20,
  author    = {Pawelczyk, Martin and Broelemann, Klaus and Kasneci, Gjergji},
  title     = {On Counterfactual Explanations under Predictive Multiplicity},
  booktitle = {Proceedings of the 36th Conference on Uncertainty in Artificial Intelligence (UAI)},
  pages     = {809--818},
  year      = {2020}
}

@misc{RAWAL20,
  author        = {Rawal, Kaivalya and Kamar, Ece and Lakkaraju, Himabindu},
  title         = {Algorithmic Recourse in the Wild: Understanding the Impact of Data and Model Shifts},
  howpublished  = {arXiv:2012.11788},
  year          = {2020},
  eprint        = {2012.11788},
  archivePrefix = {arXiv}
}

@misc{REALCAUSE20,
  author        = {Neal, Brady and Huang, Chin-Wei and Raghupathi, Sunand},
  title         = {{RealCause}: Realistic Causal Inference Benchmarking},
  howpublished  = {arXiv:2011.15007},
  year          = {2020},
  eprint        = {2011.15007},
  archivePrefix = {arXiv}
}

@inproceedings{PARIKH22,
  author    = {Parikh, Harsh and Varjao, Carlos and Xu, Louise and Tchetgen Tchetgen, Eric},
  title     = {Validating Causal Inference Methods},
  booktitle = {Proceedings of the 39th International Conference on Machine Learning (ICML)},
  year      = {2022},
  eprint    = {2202.04208},
  archivePrefix = {arXiv}
}
```

### 4.2 Entries the first file probably already added (add only if missing)

```bibtex
@inproceedings{USTUN19,
  author    = {Ustun, Berk and Spangher, Alexander and Liu, Yang},
  title     = {Actionable Recourse in Linear Classification},
  booktitle = {Proceedings of the Conference on Fairness, Accountability, and Transparency (FAT*)},
  year      = {2019},
  doi       = {10.1145/3287560.3287566}
}

@inproceedings{CARLA21,
  author    = {Pawelczyk, Martin and Bielawski, Sascha and van den Heuvel, Johannes and Richter, Tobias and Kasneci, Gjergji},
  title     = {{CARLA}: A Python Library to Benchmark Algorithmic Recourse and Counterfactual Explanation Algorithms},
  booktitle = {Proceedings of the Neural Information Processing Systems Track on Datasets and Benchmarks},
  year      = {2021}
}

@inproceedings{DOMINGUEZ22,
  author    = {Dominguez-Olmedo, Ricardo and Karimi, Amir-Hossein and Sch{\"o}lkopf, Bernhard},
  title     = {On the Adversarial Robustness of Causal Algorithmic Recourse},
  booktitle = {Proceedings of the 39th International Conference on Machine Learning},
  series    = {Proceedings of Machine Learning Research},
  volume    = {162},
  pages     = {5324--5342},
  year      = {2022}
}

@inproceedings{FRIEDMAN99,
  author    = {Friedman, Nir and Goldszmidt, Mois{\'e}s and Wyner, Abraham},
  title     = {Data Analysis with {B}ayesian Networks: A Bootstrap Approach},
  booktitle = {Proceedings of the 15th Conference on Uncertainty in Artificial Intelligence (UAI)},
  pages     = {196--205},
  year      = {1999}
}

@inproceedings{UPADHYAY21,
  author    = {Upadhyay, Sohini and Joshi, Shalmali and Lakkaraju, Himabindu},
  title     = {Towards Robust and Reliable Algorithmic Recourse},
  booktitle = {Advances in Neural Information Processing Systems},
  volume    = {34},
  pages     = {16926--16937},
  year      = {2021}
}

@inproceedings{HAMMAN23,
  author    = {Hamman, Faisal and Noorani, Erfaun and Mishra, Saumitra and Magazzeni, Daniele and Dutta, Sanghamitra},
  title     = {Robust Counterfactual Explanations for Neural Networks With Probabilistic Guarantees},
  booktitle = {Proceedings of the 40th International Conference on Machine Learning},
  series    = {Proceedings of Machine Learning Research},
  volume    = {202},
  pages     = {12351--12367},
  year      = {2023}
}

@inproceedings{PAWELCZYK23,
  author    = {Pawelczyk, Martin and Datta, Teresa and van den Heuvel, Johannes and Kasneci, Gjergji and Lakkaraju, Himabindu},
  title     = {Probabilistically Robust Recourse: Navigating the Trade-offs between Costs and Robustness in Algorithmic Recourse},
  booktitle = {International Conference on Learning Representations (ICLR)},
  year      = {2023}
}

@inproceedings{MARZARI24,
  author    = {Marzari, Luca and Leofante, Francesco and Cicalese, Ferdinando and Farinelli, Alessandro},
  title     = {Rigorous Probabilistic Guarantees for Robust Counterfactual Explanations},
  booktitle = {Proceedings of the 27th European Conference on Artificial Intelligence (ECAI)},
  series    = {Frontiers in Artificial Intelligence and Applications},
  pages     = {1059--1066},
  year      = {2024},
  doi       = {10.3233/FAIA240597}
}

@inproceedings{STEPKA25,
  author    = {St{\k{e}}pka, Ignacy and Stefanowski, Jerzy and Lango, Mateusz},
  title     = {Counterfactual Explanations with Probabilistic Guarantees on their Robustness to Model Change},
  booktitle = {Proceedings of the 31st ACM SIGKDD Conference on Knowledge Discovery and Data Mining V.1},
  pages     = {1277--1288},
  year      = {2025},
  doi       = {10.1145/3690624.3709300}
}

@inproceedings{CARMA24,
  author    = {Majumdar, Ayan and Valera, Isabel},
  title     = {{CARMA}: A Practical Framework to Generate Recommendations for Causal Algorithmic Recourse at Scale},
  booktitle = {Proceedings of the ACM Conference on Fairness, Accountability, and Transparency (FAccT)},
  pages     = {1745--1762},
  year      = {2024},
  doi       = {10.1145/3630106.3659003}
}

@misc{PLECKO26,
  author        = {Ple{\v{c}}ko, Drago and Wang, Collin and Bareinboim, Elias},
  title         = {Causal Algorithmic Recourse: Foundations and Methods},
  howpublished  = {arXiv:2605.11373},
  year          = {2026},
  month         = may,
  eprint        = {2605.11373},
  archivePrefix = {arXiv}
}
```

Notes on details:
- KARIMI20MACE, PAWELCZYK20 and PARIKH22 are cited without a PMLR volume number, because the volume was not confirmed on the records checked. Do not add one.
- ICLR (PAWELCZYK23) and the NeurIPS Datasets and Benchmarks track (CARLA21) have no page numbers; that is correct.
- If the .bib style rejects `eprint`/`archivePrefix`, delete those two lines and keep `howpublished`.

---

## 5. The text to add

### 5.1 Main version: "Origins of the idea" paragraph

**Where:** at the very start of Section II (Related Work), before subsection II-A, as an unnumbered opening paragraph. If Section II already opens with a short lead-in sentence, put this paragraph right after it.

**How to build it:** start from the template below.
- Replace each citation with the key the .bib actually uses (draft numbers like `[6]` become `\cite{<existing key>}`; KEYS become `\cite{KEY}`).
- **Remove every citation whose row is not KEEP.**
- If a sentence loses all its citations, delete the whole sentence, and keep the rest grammatical. Do not add new claims or new papers.
- Group adjacent citations in one `\cite{a,b,c}`.

Template:

> This work grew out of four lines of research. The first treats recourse as an action that a person must carry out, rather than as a nearby point [A2], [A8], [A9], following the observation that point-based counterfactuals [A1], [A3] silently assume that features can be changed independently [A4], [A6], [A7]. The second recognises that the causal model used to plan recourse is itself uncertain [B2]: minimum-cost plans found under one estimated model can fail under small errors [B3], and bootstrapping offers a simple way to represent uncertainty about both equations and graph structure [B4], [B5]. The third asks for recourse that stays valid when the model changes [A5], [C2], [C3], [C4], and bounds the probability of validity by counting successes over sampled models [C5], [C6], [C7], [C8], [C9], [C10]; we transfer this idea from classifier uncertainty to causal-model uncertainty, using an exact binomial bound [C1] on models held out from the search [C11]. The fourth is the practice of judging methods in simulated worlds fitted to real data, where the truth is known [D1], [D2], [D3], which we apply to causal recourse as in [D4], [D5]. Replay of every plan follows the abduction, action and prediction steps of Pearl [B1].

Map from template labels to citations (row number → key):
A1 [3] · A2 USTUN19 · A3 [5] · A4 BAROCAS20 · A5 VENKAT20 · A6 MAHAJAN19 · A7 KARIMI20MACE · A8 [6] · A9 [1] · B1 [26] · B2 [7] · B3 DOMINGUEZ22 · B4 [27] · B5 FRIEDMAN99 · C1 [24] · C2 PAWELCZYK20 · C3 RAWAL20 · C4 UPADHYAY21 · C5 HAMMAN23 · C6 PAWELCZYK23 · C7 MARZARI24 · C8 [19] · C9 STEPKA25 · C10 [9] · C11 [25] · D1 [23] · D2 REALCAUSE20 · D3 PARIKH22 · D4 CARMA24 · D5 PLECKO26.

Rows A10 [8], A11 [10] and A12 CARLA21 are not in the template; if marked KEEP, add them to the end of the first sentence's citation group (they are about counterfactual and recourse methods in general). LI26 never appears.

Adjust the count word in the first sentence ("four lines") if a whole line is deleted: three lines → "three", two → "two".

### 5.2 Short version for the Introduction (use only if the human wrote SHORT or BOTH)

**Where:** as the second paragraph of Section I (Introduction). If `SHORT`, do not add 5.1. If `BOTH`, add both.

> The approach builds on causal recourse [A8], [B2], on evidence that minimum-cost causal plans are fragile under model error [B3], and on probabilistic validity guarantees for counterfactuals under classifier change [C7], [C9], which we extend to uncertainty about the causal model itself.

Apply the same KEEP-only rule. If every citation in a clause is dropped, delete that clause.

---

## 6. Acknowledgment (optional, people and institutions only)

Only change the Acknowledgment if the human filled in the brackets below. If the brackets are still empty, leave the Acknowledgment exactly as it is and say so in your report.

Template (delete any clause that is not true):

> The authors thank [names of people who suggested readings or discussed the idea and are not authors] for discussions and pointers to the literature on causal algorithmic recourse.

Rules:
- Merge with the existing Acknowledgment text; do not duplicate the VIT sentence.
- Do not name Priyadharsini M here; she is a co-author.
- Do not list papers here; papers are credited in Section 5.
- Do not remove the AI-use disclosure that the first file added (IEEE Access requires AI-generated text to be disclosed in the Acknowledgment).

---

## 7. Exact steps for the agent

1. Read this whole file. Check the Mark column of Section 3. Apply Rule 5 if nothing is KEEP, Rule 6 for LI26.
2. Make a list of the KEEP rows with their keys.
3. For each KEEP row with a KEY in capitals, search the .bib for its DOI, arXiv number or exact title. If found under any key, use that key. If not found, add the entry from Section 4 exactly as written.
4. For each KEEP row with a draft number (like `[6]`), find its existing key in the .bib by title or DOI. Do not add an entry.
5. Build the paragraph of Section 5.1 (and 5.2 if asked) with only KEEP citations, and insert it where Section 5 says.
6. Apply Section 6 only if the human filled in the names.
7. Run `make v2-paper`. Fix only LaTeX or BibTeX errors that your change caused.
8. Check the build log and the PDF text for undefined citations: no `?` or `[?]` in place of a reference, no "Citation ... undefined" warnings. Check that the reference list has no duplicate entries for the same paper.
9. Run the full test suite (the draft reports 396 tests, 1 skipped). Your change should not affect it; if anything fails, stop and report it, do not "fix" code.
10. Check the page count is still under 20 pages (excluding appendices).
11. Commit once: `Idea sources: add origins paragraph and citations`.

---

## 8. Final report format (what the agent prints at the end)

```
IDEA SOURCES REPORT
Rows marked KEEP: <n>   DROP: <n>   blank: <n>
Cited in origins paragraph: <list of keys>
Version used: MAIN / SHORT / BOTH
BibTeX entries added: <list of keys>   (already present, reused: <list>)
Acknowledgment changed: yes/no
LI26 marked KEEP by mistake: yes/no (treated as DROP)
Build (make v2-paper): pass/fail   Undefined citations: <n>   Duplicate references: <n>
Tests: <passed>/<total>, <skipped> skipped
Page count: <n>
TODO(human) left: <list, or none>
Commit: <hash>
```

---

## 9. Where the details came from (for the human, not the agent)

- Papers already in the first instruction file (USTUN19, CARLA21, DOMINGUEZ22, FRIEDMAN99, UPADHYAY21, HAMMAN23, PAWELCZYK23, MARZARI24, STEPKA25, CARMA24, PLECKO26, LI26) were checked for that file on the publisher, proceedings, arXiv, Crossref or OpenAlex pages listed there.
- New papers in this file were checked on OpenAlex records (which copy the publisher's metadata) and arXiv: Barocas et al. 2020 and Venkatasubramanian and Alfano 2020 (ACM DOIs and pages), Mahajan et al. 2019 (arXiv:1912.03277), Karimi et al. AISTATS 2020 (pages 895–905; arXiv:1905.11190), Pawelczyk et al. UAI 2020 (pages 809–818; arXiv:2006.13132), Rawal et al. 2020 (arXiv:2012.11788), Neal et al. RealCause (arXiv:2011.15007), Parikh et al. ICML 2022 (arXiv:2202.04208).
- The draft's own references used here were re-checked by DOI or arXiv: [1], [3], [5], [6], [7], [8], [9], [10], [19], [23], [24], [25], [26], [27]. Two small facts the human may want to know: OpenAlex lists Clopper–Pearson with first page 404 only, so pages 404–413 come from the draft; Angelopoulos and Bates is on arXiv as "A gentle introduction to conformal prediction and distribution-free uncertainty quantification", and the journal version is the draft's [25].
- Candidates considered and left out because they could not be verified from here: FACE (Poyiadzi et al.), CERTIFAI (Sharma et al.), REVISE (Joshi et al.), and the Dorie et al. causal inference competition paper. They are real papers as far as the reviewer knows, but they were not checked, so they are not listed.

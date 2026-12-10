# IEEE Access manuscript

The manuscript is the repository-root `main.tex`. It uses the official IEEE
Access class (two columns, journal headings) and an inline bibliography, so
BibTeX is not needed.

## Files

- `main.tex`: the manuscript.
- `main.pdf` and `output/pdf/main.pdf`: the compiled manuscript.
- `output/ieee-access-source.zip`: complete LaTeX source bundle for upload
  (Overleaf or the journal system). Its unpacked copy is
  `output/ieee-access-source/`.
- `paper/generated/access/`: number macros (`values.tex`), tables and the
  results plot, all generated from saved experiment artifacts.
- `paper/verification/`: evidence behind the numbers (fresh replay report,
  headline CSVs, applicant-level significance, pytest XML).
- `paper/build_access_evidence.py`: rebuilds the generated values, tables and
  plot from the saved artifacts. It does not overwrite the artifacts.
- `paper/ieee-access/`: unmodified official class, fonts and journal assets.

## Rebuild the evidence

From the repository root, with the project dependencies installed:

```powershell
python -m pytest -q -ra -p no:cacheprovider --basetemp tmp/pytest-access --junitxml paper/verification/pytest.xml
python paper/build_access_evidence.py --replay
```

`--replay` replays every saved main-study plan through the SCM and the
classifier and checks the result against the reported tables. The synthetic
worlds keep only aggregate results, so their table is checked against the saved
summaries.

## Build the PDF

With TeX Live or MiKTeX:

```powershell
latexmk -pdf main.tex
```

The included `.latexmkrc` adds the search paths for the official class and
fonts. With Tectonic:

```powershell
tectonic -Z search-path=paper/ieee-access --keep-logs --outdir output/pdf main.tex
```

The manuscript contains a small XeTeX-only adapter, because the official
spot-color package only supports pdfLaTeX. pdfLaTeX loads the official package
unchanged.

For Overleaf, upload `output/ieee-access-source.zip` as a new project and keep
`main.tex` as the main document. The bundle places the class, fonts and
images next to `main.tex`, together with the generated tables and plot, so no
Python run is needed.

## Corrections relative to the previous draft

The previous draft was replaced on 10 December 2026. The new text keeps all
measured values, tables, equations, figures and citations, and fixes these
statements against the code and the saved logs:

1. The 12 Diabetes CAC failures at seed 3 were out-of-memory errors, not
   optimizer convergence failures.
2. The Adult DiCE run with zero usability is seed 2, not seed 1.
3. The DiCE baseline uses the `dice-ml` random-sampling generator, not
   determinantal point processes.
4. The plausibility term uses a range-scaled L1 distance normalized by the
   median target-class distance, not an L2 distance.
5. CAC returns archived plans sorted by objective with distinct action sets;
   it does not build a Pareto front.
6. The random and grid baselines are described as implemented (1,000 draws;
   cost-ordered grid enumeration capped at 200,000 evaluations).
7. The Adult DiCE bootstrap interval [+25.0, +25.0] is a single point because
   every applicant has the same paired pattern, not because of high variance.
8. No reason is claimed for the missing Adult seed runs; only the counts are
   reported.

## Known limitations (unchanged)

- Adult has four saved seeds for Wachter, DiCE and the grid reference.
- The refitted-FCM audit uses fitting data that overlap the original fit.
- Test-triggered tuning and pre-split imputation remain in the measured runs.
- No human-subject data are used for any claim.

## Template provenance

The official template was downloaded on 19 October 2026 from IEEE's
[Preparing Your Article](https://ieeeaccess.ieee.org/authors/preparing-your-article/)
page (`ACCESS_latex_template_20260513-1-1.zip`). Only the class, font files and
required journal images are bundled.

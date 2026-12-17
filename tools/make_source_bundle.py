"""Build the self-contained LaTeX source bundle for journal upload.

    python tools/make_source_bundle.py

Writes ``output/ieee-access-source/`` and ``output/ieee-access-source.zip``:
the official class, fonts and images next to ``main.tex``, the generated
numbers, tables and figures, and the verification files. Compiles on its own
(Overleaf, latexmk or tectonic) with no Python step.
"""
from __future__ import annotations

import shutil
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "output" / "ieee-access-source"
ZIP = ROOT / "output" / "ieee-access-source.zip"
TEMPLATE = ROOT / "paper" / "ieee-access"
VERIFY = ("v2_evidence.json", "v2_verified_headline.csv",
          "v2_applicant_significance.csv", "pytest.xml")
DOCS = ("PREREGISTRATION_v2.md", "PREREGISTRATION_v2_twin.md", "DEVIATIONS_v2.md")


def main() -> None:
    if OUT.exists():
        shutil.rmtree(OUT)
    OUT.mkdir(parents=True)
    for f in TEMPLATE.iterdir():
        if f.is_file():
            shutil.copy2(f, OUT / f.name)
    shutil.copy2(ROOT / "main.tex", OUT / "main.tex")
    shutil.copytree(ROOT / "bios", OUT / "bios")  # author photos for the biographies
    if (ROOT / ".latexmkrc").exists():
        shutil.copy2(ROOT / ".latexmkrc", OUT / ".latexmkrc")
    shutil.copytree(ROOT / "paper" / "generated" / "access",
                    OUT / "paper" / "generated" / "access")
    (OUT / "paper" / "verification").mkdir(parents=True)
    for name in VERIFY:
        shutil.copy2(ROOT / "paper" / "verification" / name,
                     OUT / "paper" / "verification" / name)
    for name in ("build_v2_evidence.py", "ACCESS_README.md"):
        shutil.copy2(ROOT / "paper" / name, OUT / "paper" / name)
    (OUT / "docs").mkdir()
    for name in DOCS:
        shutil.copy2(ROOT / "docs" / name, OUT / "docs" / name)
    pdf = ROOT / "output" / "pdf" / "main.pdf"
    if pdf.exists():
        shutil.copy2(pdf, OUT / "main.pdf")
    if ZIP.exists():
        ZIP.unlink()
    with zipfile.ZipFile(ZIP, "w", zipfile.ZIP_DEFLATED) as z:
        for f in sorted(OUT.rglob("*")):
            if f.is_file():
                z.write(f, f.relative_to(OUT).as_posix())
    print("bundle:", OUT, "zip:", ZIP, f"{ZIP.stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    main()

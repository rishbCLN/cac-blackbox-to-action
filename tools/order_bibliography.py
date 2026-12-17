"""Reorder main.tex's thebibliography by order of first citation, and check keys.

    python tools/order_bibliography.py          # check only
    python tools/order_bibliography.py --write  # reorder in place
"""
import re
import sys
from pathlib import Path

path = Path(__file__).resolve().parents[1] / "main.tex"
text = path.read_text(encoding="utf-8")
start = text.index(r"\begin{document}")
bib_start = text.index(r"\begin{thebibliography}")
bib_end = text.index(r"\end{thebibliography}")
# Drop LaTeX comments (a % not preceded by a backslash) before reading citations.
body = re.sub(r"(?m)(?<!\\)%.*$", "", text[start:bib_start])
order = []
for group in re.findall(r"\\cite\{([^}]*)\}", body):
    for k in (s.strip() for s in group.split(",")):
        if k not in order:
            order.append(k)
head_end = text.index("\n", bib_start) + 1
items = re.split(r"(?=\\bibitem\{)", text[head_end:bib_end])
preamble, entries = items[0], {}
for it in items[1:]:
    k = re.match(r"\\bibitem\{([^}]*)\}", it).group(1)
    entries[k] = it.rstrip() + "\n\n"
missing = [k for k in order if k not in entries]
unused = [k for k in entries if k not in order]
print(f"{len(order)} cited keys, {len(entries)} entries; missing: {missing}; unused: {unused}")
in_order = list(entries) == order
print("already in order of first citation" if in_order else "NOT in order of first citation")
if "--write" in sys.argv and not missing and not unused and not in_order:
    new = text[:head_end] + preamble + "".join(entries[k] for k in order) + text[bib_end:]
    path.write_text(new, encoding="utf-8")
    print("reordered")
sys.exit(1 if missing or unused else 0)

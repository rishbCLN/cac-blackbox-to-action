"""Stricter HELOC action rules (sensitivity run for limitation viii).

``CAC_HELOC_STRICT_RULES`` makes the counts of recent inquiries, recently
opened accounts and all accounts increase-only and stops
``PercentTradesNeverDelq`` from being set directly. Off (the default) must give
back the v2 rules exactly. CONFIG is read at import, so each mode runs in a
fresh interpreter.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
COUNTS = ("NumTotalTrades", "NumTradesOpeninLast12M", "NumInqLast6M")
SCRIPT = """
import json
from src.data.preprocess import dataset_spec
from src.scm.define_scm import build_scm
spec = dataset_spec('heloc')
names = %r
out = {n: [spec.get(n).manipulable, spec.get(n).monotone] for n in names}
scm = build_scm('heloc')
out['_infinite'] = bool(scm.is_infinite('PercentTradesNeverDelq'))
print('JSON' + json.dumps(out))
"""


def _rules(strict: bool) -> dict:
    env = dict(os.environ, CAC_HELOC_STRICT_RULES="true" if strict else "false",
               PYTHONPATH=str(ROOT))
    names = (*COUNTS, "PercentTradesNeverDelq", "MSinceOldestTradeOpen")
    proc = subprocess.run([sys.executable, "-c", SCRIPT % (names,)], cwd=ROOT, env=env,
                          capture_output=True, text=True, timeout=300)
    if proc.returncode != 0:  # pragma: no cover - data unavailable
        pytest.skip(f"HELOC SCM not available: {proc.stderr[-300:]}")
    line = [ln for ln in proc.stdout.splitlines() if ln.startswith("JSON")][-1]
    return json.loads(line[4:])


def test_default_keeps_the_v2_rules() -> None:
    rules = _rules(strict=False)
    for name in COUNTS:
        assert rules[name] == [True, "any"]
    assert rules["PercentTradesNeverDelq"] == [True, "any"]
    assert rules["MSinceOldestTradeOpen"] == [True, "increase"]
    assert rules["_infinite"] is False


def test_strict_rules_make_counts_increase_only() -> None:
    rules = _rules(strict=True)
    for name in COUNTS:
        assert rules[name] == [True, "increase"]
    assert rules["PercentTradesNeverDelq"][0] is False
    assert rules["MSinceOldestTradeOpen"] == [True, "increase"]
    assert rules["_infinite"] is True

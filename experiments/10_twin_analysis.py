"""Experiment 10 — analyse the twin-world results (experiment 09).

    python experiments/10_twin_analysis.py            # every dataset found
    python experiments/10_twin_analysis.py --tag _dev

Writes, under ``CONFIG.RESULTS_DIR / "twin"``:

``summary.csv``       per dataset and method: V, promised, U_own, U_true, U_shift,
                      cost of the first promised plan, true-outcome gain
``tests.csv``         exact McNemar on U_true, CAC-R against every other method,
                      Holm-corrected within each dataset
``calibration.csv``   promised plans binned by audit-ensemble agreement: how often
                      they truly work
``certificate.csv``   per dataset: how well the certificate and the single-SCM
                      replay predict true success (AUC, Brier), and how often
                      plans with a high bound truly work
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import CONFIG  # noqa: E402
from src.evaluation import significance  # noqa: E402

ORDER = ("random", "wachter", "dice", "mint", "cac", "cac_d", "cac_r", "prob")
REFERENCE = "cac_r"
BINS = (0.0, 0.5, 0.8, 0.95, 1.0001)


def wilson(k: float, n: float, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return float("nan"), float("nan")
    p = k / n
    den = 1 + z * z / n
    mid = (p + z * z / (2 * n)) / den
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return float(mid - half), float(mid + half)


def _applicants(plans: pd.DataFrame) -> pd.DataFrame:
    p = plans.copy()
    for col in ("valid", "actionable", "R_own", "R_true", "R_shift"):
        p[col] = p[col].astype("boolean").fillna(False).astype(bool)
    p["promised"] = p["valid"] & p["actionable"]
    p["U_own"] = p["R_own"] & p["actionable"]
    p["U_true"] = p["R_true"] & p["actionable"]
    p["U_shift"] = p["R_shift"] & p["actionable"]
    keys = ["dataset", "world", "method", "record"]
    out = p.groupby(keys, sort=False)[["valid", "promised", "U_own", "U_true",
                                       "U_shift"]].any().reset_index()
    first = (p[p["promised"]].sort_values("rank").groupby(keys).head(1)
             .set_index(keys))
    idx = out.set_index(keys).index
    out["first_works"] = first["U_true"].reindex(idx).astype("boolean").fillna(False).to_numpy(bool)
    out["first_cost"] = first["cost"].reindex(idx).to_numpy(float)
    out["first_gain"] = first["true_gain"].reindex(idx).to_numpy(float)
    out["first_cert"] = first["cert_lower"].reindex(idx).to_numpy(float)
    return out, p


def _auc(score: np.ndarray, label: np.ndarray) -> float:
    from sklearn.metrics import roc_auc_score  # noqa: PLC0415

    if len(np.unique(label)) < 2:
        return float("nan")
    return float(roc_auc_score(label, score))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--tag", default="")
    args = parser.parse_args(argv)
    folder = CONFIG.RESULTS_DIR / "twin"
    files = sorted(folder.glob(f"plans_*{args.tag}.csv"))
    # Exact tag only: "_stress" must not pick up "plans_heloc_strict_stress.csv".
    files = [f for f in files if f.stem == "plans_" + f.stem.split("_")[1] + args.tag]
    if not files:
        print("no twin results in", folder)
        return 1
    plans = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    app, p = _applicants(plans)

    rows = []
    for (d, m), g in app.groupby(["dataset", "method"], sort=False):
        n = len(g)
        lo, hi = wilson(g.U_true.sum(), n)
        rows.append({"dataset": d, "method": m, "n": n, "worlds": g.world.nunique(),
                     "V": g.valid.mean(), "promised": g.promised.mean(),
                     "U_own": g.U_own.mean(), "U_true": g.U_true.mean(),
                     "U_true_lo": lo, "U_true_hi": hi, "U_shift": g.U_shift.mean(),
                     "first_works": g.first_works.mean(),
                     "first_cost": g.first_cost.mean(), "first_gain": g.first_gain.mean(),
                     "first_cert": g.first_cert.mean()})
    summary = pd.DataFrame(rows)
    summary["_m"] = summary.method.map({m: i for i, m in enumerate(ORDER)})
    summary = summary.sort_values(["dataset", "_m"]).drop(columns="_m")
    summary.to_csv(folder / f"summary{args.tag}.csv", index=False)

    tests = []
    keys = ["dataset", "world", "record"]
    for d, g in app.groupby("dataset"):
        ref = g[g.method == REFERENCE].set_index(keys).sort_index()
        raw = []
        for m in ORDER:
            if m == REFERENCE or m not in set(g.method):
                continue
            other = g[g.method == m].set_index(keys).sort_index()
            common = ref.index.intersection(other.index)
            for metric in ("U_true", "first_works"):
                mc = significance.mcnemar(ref.loc[common, metric].to_numpy(),
                                          other.loc[common, metric].to_numpy())
                raw.append({"dataset": d, "method": m, "metric": metric,
                            "n": mc.n_pairs, "ref_only": mc.reference_only,
                            "other_only": mc.other_only,
                            "gap": float(ref.loc[common, metric].mean()
                                         - other.loc[common, metric].mean()),
                            "p_raw": mc.p_value})
        for metric in ("U_true", "first_works"):
            fam = [r for r in raw if r["metric"] == metric]
            for r, (_, adj, rej) in zip(fam, significance.holm_bonferroni(
                    [r["p_raw"] for r in fam])):
                r.update(p_holm=adj, reject=rej)
        tests.extend(raw)
    pd.DataFrame(tests).to_csv(folder / f"tests{args.tag}.csv", index=False)

    promised = p[p.promised].copy()
    promised["agree"] = promised.cert_k / promised.cert_m
    cal = []
    for d, g in list(promised.groupby("dataset")) + [("all", promised)]:
        for lo_b, hi_b in zip(BINS[:-1], BINS[1:]):
            b = g[(g.agree >= lo_b) & (g.agree < hi_b)]
            k, n = int(b.R_true.sum()), len(b)
            lo, hi = wilson(k, n)
            cal.append({"dataset": d, "bin_lo": lo_b, "bin_hi": min(hi_b, 1.0), "n": n,
                        "agree_mean": b.agree.mean() if n else np.nan,
                        "bound_mean": b.cert_lower.mean() if n else np.nan,
                        "true_rate": k / n if n else np.nan, "lo": lo, "hi": hi})
    pd.DataFrame(cal).to_csv(folder / f"calibration{args.tag}.csv", index=False)

    cert = []
    for d, g in list(promised.groupby("dataset")) + [("all", promised)]:
        y = g.R_true.to_numpy(bool)
        top = g[g.cert_k == g.cert_m]
        cert.append({
            "dataset": d, "n_plans": len(g), "true_rate": y.mean(),
            "auc_cert": _auc(g.agree.to_numpy(), y),
            "auc_single": _auc(g.R_own.to_numpy(float), y),
            "brier_cert": float(np.mean((g.agree.to_numpy() - y) ** 2)),
            "brier_single": float(np.mean((g.R_own.to_numpy(float) - y) ** 2)),
            "n_full": len(top), "full_true_rate": top.R_true.mean() if len(top) else np.nan,
            "full_bound": top.cert_lower.mean() if len(top) else np.nan,
            "covered": bool(len(top) and top.R_true.mean() >= top.cert_lower.mean()),
        })
    pd.DataFrame(cert).to_csv(folder / f"certificate{args.tag}.csv", index=False)

    pd.set_option("display.width", 200)
    print(summary.round(3).to_string(index=False))
    print(pd.DataFrame(tests).round(4).to_string(index=False))
    print(pd.DataFrame(cal).round(3).to_string(index=False))
    print(pd.DataFrame(cert).round(3).to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

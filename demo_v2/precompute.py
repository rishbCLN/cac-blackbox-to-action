"""Pre-compute what the demo would otherwise build on the first click.

    python -m demo_v2.precompute                 # every dataset
    python -m demo_v2.precompute heloc german    # some

For each dataset this builds and caches the audit ensemble (20 SCMs, for the
certificates) and the search ensemble (10 SCMs, for CAC-R), then runs CAC-R on
the first 100 rejected applicants the demo shows, so its advice and the crowd
view are instant. Everything is written to ``demo_v2/cache``.
"""

from __future__ import annotations

import sys
import time

import joblib
from threadpoolctl import threadpool_limits

from demo_v2.engine import CACHE, engine
from demo_v2.labels import DATASETS


def run(ds: str, n: int = 100) -> None:
    e = engine(ds)
    t0 = time.perf_counter()
    e.ensemble("audit")
    e.ensemble("search")
    print(f"{ds}: ensembles ready in {time.perf_counter() - t0:.0f}s", flush=True)
    records = [p["record"] for p in e.people(n)]
    path = CACHE / f"cacr_{ds}.joblib"
    plans = joblib.load(path) if path.exists() else {}
    method = e.method("cac_r")
    t0 = time.perf_counter()
    with threadpool_limits(limits=1):
        for i, r in enumerate(records):
            if r in plans:
                continue
            try:
                plans[r] = list(method.generate(e.row(r), y_target=1, k=5))
            except Exception as exc:  # noqa: BLE001 - shown as "no advice found"
                print(f"{ds} #{r}: {type(exc).__name__}: {exc}", flush=True)
                plans[r] = []
            if (i + 1) % 10 == 0:
                joblib.dump(plans, path)
                print(f"{ds}: {i + 1}/{len(records)} ({time.perf_counter() - t0:.0f}s)",
                      flush=True)
    joblib.dump(plans, path)
    e._cacr = None  # reload on next use
    print(f"{ds}: CAC-R plans cached for {len(plans)} applicants", flush=True)


def main(argv: list[str]) -> None:
    for ds in argv or list(DATASETS):
        run(ds)


if __name__ == "__main__":
    main(sys.argv[1:])

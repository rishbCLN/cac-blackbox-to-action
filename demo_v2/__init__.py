"""Demo v2 package.

The demo shows the v2 study: it reads the v2 artifacts under ``runs/v2`` (models,
processed data, saved plans, twin-world results) whenever they exist. Set any
``CAC_*`` variable yourself to point it elsewhere.
"""

import os
from pathlib import Path

_V2 = Path(__file__).resolve().parents[1] / "runs" / "v2"
if (_V2 / "models").exists():
    for _key, _sub in (("DATA_PROCESSED", "data/processed"), ("MODELS_DIR", "models"),
                       ("RESULTS_DIR", "results"), ("LOG_DIR", "logs"),
                       ("FIGURES_DIR", "figures"), ("TABLES_DIR", "tables")):
        os.environ.setdefault("CAC_" + _key, str(_V2 / _sub))
# Thousands of tiny tree predictions per request: one OpenMP thread each is
# much faster than a full pool per call.
os.environ.setdefault("OMP_NUM_THREADS", "1")

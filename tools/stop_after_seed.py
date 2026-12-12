"""Stop the main significance process once a given (dataset, method, seed) is saved.

Used once in v2 to split the remaining seeds over parallel workers: the main
process keeps the seeds it has started, the workers take the rest.

    python tools/stop_after_seed.py PID CSV DATASET METHOD SEED
"""
import os
import signal
import sys
import time

import pandas as pd

pid, csv, dataset, method, seed = sys.argv[1:6]
while True:
    try:
        runs = pd.read_csv(csv)
        hit = runs[(runs.dataset == dataset) & (runs.method == method)
                   & (runs.seed == int(seed))]
        if len(hit):
            os.kill(int(pid), signal.SIGTERM)
            print(time.strftime("%F %T"), "stopped", pid, "after", dataset, method, seed)
            break
    except (OSError, ValueError, KeyError) as exc:  # file mid-write or process gone
        print(time.strftime("%F %T"), "retry:", exc)
    time.sleep(20)

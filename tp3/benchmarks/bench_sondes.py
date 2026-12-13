#!/usr/bin/env python3
"""Cout de l'instrumentation : meme simulation avec et sans les sondes de
chaque pas (--step-probes). Avec les sondes, un Kokkos::fence() et un
chronometre encadrent le calcul et les traitements de chaque pas ; sans,
la boucle n'a qu'un fence final et seul run_s est mesure.

Cas : sans sortie, et statistiques in situ tous les 50 pas. Chaque cas est
execute 1 fois pour chauffer puis --runs fois, dans un ordre melange avec
une graine fixe. Le temps exterieur (wall_s) est mesure par ce script.

Sortie : <out>/runs.csv (une ligne par execution), <out>/resume.csv
(mediane, min, max) et <out>/env.json.
"""
import argparse
import json
import os
import random
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tp3" / "benchmarks"))
import env_info  # noqa: E402

MODES = {
    "sans_sortie": [],
    "stats_gpu": ["--stats-interval=50", "--stats-mode=gpu"],
}


def run_one(exe, elements, mode, probes, threads, tmp):
    metrics = Path(tmp) / "metrics.json"
    cmd = [str(exe), f"--ex={elements}", f"--ey={elements}", f"--ez={elements}",
           "--order=2", "--dt=0.001", "--timemax=1.5", "--quiet=true",
           "--record-receivers=false", f"--step-probes={str(probes).lower()}",
           f"--metrics-file={metrics}"] + MODES[mode]
    if mode == "stats_gpu":
        cmd.append(f"--stats-file={Path(tmp) / 'stats.csv'}")
    env = dict(os.environ, OMP_NUM_THREADS=str(threads), OMP_PROC_BIND="spread", OMP_PLACES="threads")
    start = time.perf_counter()
    subprocess.run(cmd, check=True, env=env, cwd=tmp,
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    wall = time.perf_counter() - start
    m = json.loads(metrics.read_text())
    return dict(wall_s=wall, total_s=m["total_s"], initial_s=m["initial_s"],
                run_s=m["run_s"], compute_s=m["compute_s"], backend=m["backend"])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--exe", action="append", required=True,
                    help="executable semproxy (repeter pour CPU et GPU)")
    ap.add_argument("--sizes", default="10,15,20", help="elements par axe")
    ap.add_argument("--runs", type=int, default=5)
    ap.add_argument("--warmups", type=int, default=1)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--out", type=Path, default=ROOT / "tp3/results/sondes")
    a = ap.parse_args()

    a.exe = [str(Path(e).resolve()) for e in a.exe]
    a.out = a.out.resolve()
    a.out.mkdir(parents=True, exist_ok=True)
    env_info.write(a.out / "env.json", a.exe[-1],
                   note=f"{a.warmups} chauffe + {a.runs} mesures par cas, ordre melange (graine 328)",
                   executables=a.exe)
    sizes = [int(s) for s in a.sizes.split(",")]
    cases = [(exe, n, mode, probes) for exe in a.exe for n in sizes
             for mode in MODES for probes in (True, False)]
    rng = random.Random(328)
    schedule = [(w, rep, c) for w, count in ((True, a.warmups), (False, a.runs))
                for rep in range(1, count + 1) for c in rng.sample(cases, len(cases))]
    rows = []
    for warmup, rep, (exe, n, mode, probes) in schedule:
        with tempfile.TemporaryDirectory(prefix="sondes-", dir=a.out) as tmp:
            r = run_one(exe, n, mode, probes, a.threads, tmp)
        r.update(elements=n, mode=mode, probes=int(probes), run=rep, warmup=int(warmup))
        rows.append(r)
        print(f"{'chauffe' if warmup else f'mesure {rep}'} {r['backend']} {n} {mode} "
              f"sondes={int(probes)} run_s={r['run_s']:.4f} wall_s={r['wall_s']:.3f}", flush=True)
    raw = pd.DataFrame(rows)
    raw.to_csv(a.out / "runs.csv", index=False)
    kept = raw[raw.warmup == 0]
    summary = kept.groupby(["backend", "elements", "mode", "probes"])[["run_s", "wall_s", "compute_s"]] \
                  .agg(["median", "min", "max"])
    summary.columns = ["_".join(c) for c in summary.columns]
    summary.reset_index().to_csv(a.out / "resume.csv", index=False)
    print(summary.round(4).to_string())


if __name__ == "__main__":
    main()

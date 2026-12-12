#!/usr/bin/env python3
"""Campagne de TEMPS de la quantification (TP3 partie 2a), selon l'annexe
"Methodologie de mesure". A lancer sur la machine GPU (build CUDA) ; sur CPU
le script marche aussi, mais env.json le signale (pas de transferts GPU-hote).

Pour chaque taille (S, M, L) et chaque configuration :
  sans_sortie   aucun snapshot           -> temps de calcul de reference
  snapshots     snapshots CSV seuls      -> cout des sorties ; sur GPU, l'ecart
                                            de compute_s avec sans_sortie montre
                                            le retour des pages UVM vers le GPU
  int8, int8+gpu, int16, int16+gpu (+novalid, --compress-no-csv 1)
                -> cout de la quantification CPU vs GPU, octets lus par l'hote
--repeat executions par configuration (la 1re est ecartee : initialisation
CUDA/Kokkos, cache froid), en --io-sync buffered et/ou fsync. Mediane, min, max.

Temps par phase lus dans le JSON --metrics-file (compute_s, snapshot_write_s,
fsync_s, other_processing_s, total_s) et, pour la quantification, dans
compress_stats.csv (quantize_ms, copy_ms, write_ms, fsync_ms, host_bytes ;
1re ligne de chaque run ecartee : premier lancement de kernel).

Sorties dans --out : env.json, runs.csv (brut, une ligne par execution),
resume.csv (mediane / min / max par configuration).

Exemples (depuis la racine du depot) :
  python3 tp3/benchmarks/bench_p2_timings.py --exe build-cuda/bin/semproxy --out tp3/results/p2/timings_gpu
  python3 tp3/benchmarks/bench_p2_timings.py --sizes S --repeat 3 --io-sync buffered --out /tmp/essai
"""
import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))
import env_info  # noqa: E402

# Configurations de reference du groupe (meme maillage que les autres parties)
SIZES = {"S": (20, 5), "M": (40, 10), "L": (50, 13)}   # elements/direction, intervalle snapshots
CONFIGS = ["sans_sortie", "snapshots", "int8", "int8+gpu", "int16", "int16+gpu"]
TIME_KEYS = ["total_s", "run_s", "compute_s", "snapshot_write_s", "fsync_s", "other_processing_s"]


def run_one(a, size, config, sync, rep):
    n, interval = SIZES[size]
    d = Path(a.out) / size / config.replace("+", "_")
    d.mkdir(parents=True, exist_ok=True)
    tag = f"{sync}_{rep}"
    snaps = d / f"snaps_{tag}"
    shutil.rmtree(snaps, ignore_errors=True)
    metrics = d / f"metrics_{tag}.json"
    cmd = [a.exe, "--ex", str(n), "--ey", str(n), "--ez", str(n), "--timemax", str(a.timemax),
           "--auto-dt", "--quiet", "--io-sync", sync, "--metrics-file", str(metrics)]
    if config != "sans_sortie":
        cmd += ["--is-snapshots", "--snap-time-interval", str(interval), "--snap-folder", str(snaps)]
    if config.startswith("int"):
        cmd += ["--insitu-compress", f"{config}+novalid", "--compress-no-csv", "1"]
    res = subprocess.run(cmd, capture_output=True, text=True)
    (d / f"semproxy_{tag}.log").write_text(res.stdout + res.stderr)
    if res.returncode != 0:
        raise SystemExit(f"echec {size} {config} ({tag}), voir {d}/semproxy_{tag}.log")
    m = json.loads(metrics.read_text())
    row = dict(size=size, config=config, io_sync=sync, rep=rep, nodes=m.get("nodes"),
               steps=m.get("steps"), backend=m.get("backend"), execution_space=m.get("execution_space"),
               snapshot_count=m.get("snapshot_count"), snapshot_bytes=m.get("snapshot_bytes"),
               **{k: m.get(k) for k in TIME_KEYS})
    cs = snaps / "compress_stats.csv"
    if cs.exists():
        c = pd.read_csv(cs)
        c = c.iloc[1:] if len(c) > 1 else c        # 1re ligne : premier lancement de kernel
        row.update(quantize_ms=c.quantize_ms.median(), copy_ms=c.copy_ms.median(),
                   host_bytes=c.host_bytes.median(), cpm_bytes=c.bytes_cpm.median(),
                   raw_bytes=c.bytes_raw.median(), impl=c.impl.iloc[0],
                   write_ms=c.write_ms.median() if "write_ms" in c else None,
                   cpm_fsync_ms=c.fsync_ms.median() if "fsync_ms" in c else None)
        shutil.copy(cs, d / f"compress_stats_{tag}.csv")
    if not a.keep_snaps:
        shutil.rmtree(snaps, ignore_errors=True)
    return row


def summarize(raw, repeat):
    out = []
    for keys, g in raw.groupby(["size", "config", "io_sync"], sort=False):
        t = g[g.rep > 0] if repeat > 1 else g
        r = dict(zip(["size", "config", "io_sync"], keys), n_mesures=len(t), nodes=g.nodes.iloc[0],
                 steps=g.steps.iloc[0], execution_space=g.execution_space.iloc[0])
        for k in TIME_KEYS + ["quantize_ms", "copy_ms", "write_ms", "cpm_fsync_ms", "host_bytes",
                              "cpm_bytes", "raw_bytes"]:
            if k in t and t[k].notna().any():
                r[f"{k}_med"], r[f"{k}_min"], r[f"{k}_max"] = t[k].median(), t[k].min(), t[k].max()
        out.append(r)
    s = pd.DataFrame(out)
    # surcouts par rapport a la reference sans sortie (meme taille, meme io-sync)
    for (size, sync), g in s.groupby(["size", "io_sync"]):
        ref = g[g.config == "sans_sortie"]
        if len(ref):
            idx = g.index
            s.loc[idx, "surcout_total_%"] = 100 * (s.loc[idx, "total_s_med"] / ref.total_s_med.iloc[0] - 1)
            s.loc[idx, "surcout_calcul_%"] = 100 * (s.loc[idx, "compute_s_med"] / ref.compute_s_med.iloc[0] - 1)
    return s


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--exe", default=str(ROOT / "build-openmp/bin/semproxy"))
    ap.add_argument("--out", default="tp3/results/p2/timings")
    ap.add_argument("--sizes", nargs="+", default=list(SIZES), choices=list(SIZES))
    ap.add_argument("--configs", nargs="+", default=CONFIGS, choices=CONFIGS)
    ap.add_argument("--timemax", type=float, default=0.5)
    ap.add_argument("--repeat", type=int, default=6, help="executions par configuration (la 1re est ecartee)")
    ap.add_argument("--io-sync", nargs="+", default=["buffered", "fsync"], choices=["buffered", "fsync"])
    ap.add_argument("--keep-snaps", action="store_true")
    a = ap.parse_args()
    if a.repeat < 6:
        print(f"note : --repeat {a.repeat} < 6 -> moins de 5 mesures retenues (annexe : au moins 5)")

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    info = env_info.write(out / "env.json", a.exe,
                          note=f"temps : {a.repeat} executions/config, 1re ecartee ; io-sync {'/'.join(a.io_sync)} ; "
                               "lectures/ecritures sur le systeme de fichiers indique",
                          config={"sizes": {s: SIZES[s] for s in a.sizes}, "timemax": a.timemax,
                                  "configs": a.configs, "repeat": a.repeat})
    if info["gpu"] == "aucun":
        print("ATTENTION : pas de GPU detecte -> mesures CPU (backend OpenMP), a indiquer dans le rapport ;"
              " les transferts GPU-hote n'existent pas")

    rows = []
    for size in a.sizes:
        for config in a.configs:
            for sync in a.io_sync:
                for rep in range(a.repeat):
                    print(f">>> {size} {config} [{sync}] {rep + 1}/{a.repeat}", flush=True)
                    rows.append(run_one(a, size, config, sync, rep))
                    pd.DataFrame(rows).to_csv(out / "runs.csv", index=False)   # sauvegarde au fil de l'eau
    raw = pd.DataFrame(rows)
    s = summarize(raw, a.repeat)
    s.to_csv(out / "resume.csv", index=False)
    cols = [c for c in ["size", "config", "io_sync", "n_mesures", "compute_s_med", "compute_s_min", "compute_s_max",
                        "quantize_ms_med", "copy_ms_med", "write_ms_med", "host_bytes_med", "snapshot_write_s_med",
                        "fsync_s_med", "surcout_total_%"] if c in s]
    with pd.option_context("display.width", 240, "display.max_columns", 20):
        print(s[cols].to_string(index=False, float_format=lambda x: f"{x:.3g}"))
    print(f"\n{out / 'runs.csv'} (brut), {out / 'resume.csv'} (mediane/min/max), {out / 'env.json'}")


if __name__ == "__main__":
    main()

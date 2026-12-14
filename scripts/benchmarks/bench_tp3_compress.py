#!/usr/bin/env python3
"""TP3 benchmark: in-situ lossless compression (RLE / delta) and steering.

Reference configuration of the project: S/M/L = 10/15/20 elements per
direction, dt = 0.001 s (fixed), timemax = 1.5 s, one snapshot every 50 steps.

Every (size, configuration, io-sync) case is run `warmups` times (discarded)
then `runs` times. Phase times come from the --metrics-file JSON of semproxy
(compute_s, snapshot_write_s, fsync_s, other_processing_s, total_s);
compression ratios and errors come from the --compress-file CSV.

Outputs in --output:
  env.json      machine, GPU, file system, commit, build options
  runs.csv      one line per measured run (raw data)
  summary.csv   median, min and max per case, overhead vs baseline
"""
import argparse
import csv
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tp3" / "benchmarks"))
import env_info  # noqa: E402

SIZES = {"S": 10, "M": 15, "L": 20}
COMPRESS = ["raw+rle", "f16+rle", "int16+rle", "int8+rle", "int8+delta+rle"]
STEER_K = [1, 10, 100]
NOCSV = "int8+rle_nocsv"  # int8+rle, compressed snapshots replace the CSV

RE_STEER = re.compile(r"Steering : (\d+) reads .*total ([0-9.eE+-]+) ms")
RE_SISMO = re.compile(
    r"\[compress-sismo\] rcv=0 .* ratio=([0-9.eE+-]+) rmse_norm=([0-9.eE+-]+)")

TIME_KEYS = ["total_s", "run_s", "compute_s", "snapshot_write_s", "fsync_s",
             "other_processing_s"]
METRICS = TIME_KEYS + ["snapshot_bytes", "snap_ratio", "stored_bytes",
                       "csv_bytes", "compress_ms", "write_ms", "rmse_norm_max",
                       "dvar_rel_max", "sismo_ratio", "sismo_rmse_norm",
                       "steer_reads", "steer_ms"]


def read_compress(path):
    """Aggregate the per-snapshot compression CSV of one run."""
    s = dict(raw=0.0, stored=0.0, comp_ms=0.0, write_ms=0.0, csv_bytes=0.0,
             rmse=0.0, dvar=0.0)
    with path.open() as f:
        for row in csv.DictReader(f):
            s["raw"] += float(row["raw_bytes"])
            s["stored"] += float(row["stored_bytes"])
            s["comp_ms"] += float(row["time_ms"])
            s["write_ms"] += float(row["write_ms"])
            s["csv_bytes"] += float(row["csv_bytes"])
            s["rmse"] = max(s["rmse"], float(row["rmse_norm"]))
            s["dvar"] = max(s["dvar"], abs(float(row["d_var_rel"])))
    return s


def plot_snapshot_ratios(directory):
    path = directory / "snapshots.csv"
    if not path.is_file():
        raise SystemExit(f"Mesures par snapshot absentes : {path}")
    data = pd.read_csv(path)
    data = data[data.warmup == 0]
    policy = "buffered" if "buffered" in set(data.io_sync) else "fsync"
    data = data[data.io_sync == policy]
    metadata = json.loads((directory / "env.json").read_text())
    dt = metadata["config"]["dt"]
    sys.path.insert(0, str(ROOT / "tp2" / "benchmarks"))
    from plot_tp2_benchmarks import draw

    panels = []
    for mode in ("raw+rle", "int8+rle"):
        curves = []
        times = None
        for size in SIZES:
            group = data[(data.config == mode) & (data["size"] == size)]
            if group.empty:
                continue
            ratios = (group.raw_bytes / group.stored_bytes).groupby(group.step)
            values = ratios.median().sort_index()
            current_times = [(step + 1) * dt for step in values.index]
            if times is not None and current_times != times:
                raise ValueError("Instants des snapshots incompatibles")
            times = current_times
            curves.append(dict(label=size, values=values.tolist()))
        if curves:
            panels.append(dict(
                title=mode, ylabel="Float32 brut / fichier compresse",
                xlabel="Temps physique (s)", x=times,
                ticks=[f"{v:.2f}" if i % 5 == 0 else ""
                       for i, v in enumerate(times)],
                series=curves,
            ))
    if not panels:
        raise SystemExit("Aucune serie raw+rle ou int8+rle a tracer")
    draw(directory, "ratios_par_snapshot",
         "Evolution du taux de compression des snapshots — " + policy, panels)


def run_one(a, size, config, sync, tag, work):
    n = SIZES[size]
    snap = work / "snaps"
    shutil.rmtree(snap, ignore_errors=True)
    snap.mkdir(parents=True)
    cmp_csv = work / "compress.csv"
    metrics = work / "metrics.json"
    ctl = work / "steer.txt"
    cmd = [str(a.exe), "--ex", str(n), "--ey", str(n), "--ez", str(n),
           "--dt", str(a.dt), "--timemax", str(a.timemax), "--quiet",
           "--is-snapshots", "1", "--snap-time-interval", str(a.interval),
           "--snap-folder", str(snap), "--io-sync", sync,
           "--metrics-file", str(metrics)]
    if config in COMPRESS or config == NOCSV:
        mode = "int8+rle" if config == NOCSV else config
        cmd += ["--insitu-compress", mode, "--compress-file", str(cmp_csv)]
        if config == NOCSV:
            cmd += ["--compress-no-csv", "1"]
    if config.startswith("steer_k"):
        ctl.write_text(f"snap_interval={a.interval}\n")
        cmd += ["--insitu-extra", "steering", "--steer-file", str(ctl),
                "--steer-interval", config[len("steer_k"):]]
    env = dict(os.environ, OMP_NUM_THREADS=str(a.threads))
    res = subprocess.run(cmd, capture_output=True, text=True, env=env)
    text = res.stdout + res.stderr
    log = Path(a.output) / "logs" / size / config / f"{tag}.log"
    log.parent.mkdir(parents=True, exist_ok=True)
    log.write_text(text)
    if res.returncode != 0:
        raise SystemExit(f"run failed ({size} {config} {tag}), see {log}")

    j = json.loads(metrics.read_text())
    m = {k: j.get(k) for k in TIME_KEYS}
    m.update(snapshot_bytes=j.get("snapshot_bytes"), steps=j.get("steps"),
             nodes=j.get("nodes"), backend=j.get("backend"),
             execution_space=j.get("execution_space"))
    if config in COMPRESS or config == NOCSV:
        with cmp_csv.open(newline="") as handle:
            for row in csv.DictReader(handle):
                a.snapshot_rows.append(dict(
                    size=size, config=config, io_sync=sync, run=tag,
                    warmup=int("warmup" in tag), **row,
                ))
        c = read_compress(cmp_csv)
        m.update(snap_ratio=c["raw"] / c["stored"], stored_bytes=c["stored"],
                 csv_bytes=c["csv_bytes"], compress_ms=c["comp_ms"],
                 write_ms=c["write_ms"], rmse_norm_max=c["rmse"],
                 dvar_rel_max=c["dvar"])
        s = RE_SISMO.search(text)
        if s:
            m.update(sismo_ratio=float(s.group(1)),
                     sismo_rmse_norm=float(s.group(2)))
    st = RE_STEER.search(text)
    if st:
        m.update(steer_reads=int(st.group(1)), steer_ms=float(st.group(2)))
    shutil.rmtree(snap, ignore_errors=True)
    return m


def summarize(raw):
    out = []
    for keys, g in raw.groupby(["size", "config", "io_sync"], sort=False):
        r = dict(zip(["size", "config", "io_sync"], keys), n_runs=len(g),
                 nodes=g.nodes.iloc[0], steps=g.steps.iloc[0],
                 execution_space=g.execution_space.iloc[0])
        for k in METRICS:
            if k in g and g[k].notna().any():
                v = g[k].astype(float)
                r[f"{k}_med"], r[f"{k}_min"], r[f"{k}_max"] = v.median(), v.min(), v.max()
        out.append(r)
    s = pd.DataFrame(out)
    for _, g in s.groupby(["size", "io_sync"]):
        ref = g[g.config == "baseline"]
        if len(ref):
            s.loc[g.index, "overhead_total_%"] = 100 * (
                g.total_s_med / ref.total_s_med.iloc[0] - 1)
    return s


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--exe", default=str(ROOT / "build-openmp/bin/semproxy"))
    ap.add_argument("--output", default="tp3/results/compress")
    ap.add_argument("--sizes", default="S,M,L")
    ap.add_argument("--runs", type=int, default=5)
    ap.add_argument("--warmups", type=int, default=1)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--dt", type=float, default=0.001)
    ap.add_argument("--timemax", type=float, default=1.5)
    ap.add_argument("--interval", type=int, default=50)
    ap.add_argument("--io-sync", nargs="+", default=["buffered", "fsync"],
                    choices=["buffered", "fsync"])
    ap.add_argument("--configs", default="")
    ap.add_argument("--plot-only", type=Path)
    a = ap.parse_args()
    if a.plot_only:
        plot_snapshot_ratios(a.plot_only)
        return
    a.snapshot_rows = []

    a.exe = Path(a.exe).resolve()
    if not a.exe.is_file():
        sys.exit(f"Executable not found: {a.exe}")
    out = Path(a.output)
    out.mkdir(parents=True, exist_ok=True)
    work = out / "work"
    work.mkdir(exist_ok=True)

    configs = ["baseline"] + COMPRESS + [NOCSV] + [f"steer_k{k}" for k in STEER_K]
    if a.configs:
        configs = a.configs.split(",")
    sizes = a.sizes.split(",")
    env_info.write(out / "env.json", str(a.exe),
                   note=f"{a.warmups} warm-up + {a.runs} runs per case, "
                        f"io-sync {'/'.join(a.io_sync)}",
                   config={"sizes": {s: SIZES[s] for s in sizes}, "dt": a.dt,
                           "timemax": a.timemax, "interval": a.interval,
                           "threads": a.threads, "configs": configs,
                           "runs": a.runs, "warmups": a.warmups})

    rows = []
    for size in sizes:
        for config in configs:
            for sync in a.io_sync:
                for i in range(a.warmups + a.runs):
                    warm = i < a.warmups
                    tag = f"{sync}_warmup{i}" if warm else f"{sync}_run{i - a.warmups}"
                    m = run_one(a, size, config, sync, tag, work)
                    print(f"[{size} {config} {sync}] {tag}: compute "
                          f"{m['compute_s']:.2f}s write {m['snapshot_write_s']:.3f}s "
                          f"fsync {m['fsync_s']:.3f}s", flush=True)
                    if not warm:
                        rows.append(dict(size=size, config=config, io_sync=sync,
                                         run=i - a.warmups, **m))
                        pd.DataFrame(rows).to_csv(out / "runs.csv", index=False)
    shutil.rmtree(work, ignore_errors=True)
    s = summarize(pd.DataFrame(rows))
    s.to_csv(out / "summary.csv", index=False)
    if a.snapshot_rows:
        pd.DataFrame(a.snapshot_rows).to_csv(out / "snapshots.csv", index=False)
        if {"raw+rle", "int8+rle"} & set(configs):
            plot_snapshot_ratios(out)
    cols = [c for c in ["size", "config", "io_sync", "compute_s_med",
                        "snapshot_write_s_med", "fsync_s_med", "snap_ratio_med",
                        "overhead_total_%"] if c in s]
    with pd.option_context("display.width", 200, "display.max_columns", 20):
        print(s[cols].to_string(index=False, float_format=lambda x: f"{x:.3g}"))
    print(f"\n{out / 'runs.csv'}, {out / 'summary.csv'}, {out / 'env.json'}")


if __name__ == "__main__":
    main()

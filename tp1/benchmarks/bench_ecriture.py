#!/usr/bin/env python3
"""Cout d'ecriture d'un fichier selon sa taille et la sequence d'appels,
mesure dans le meme etat du systeme de fichiers pour tous les cas.

Chaque cas ecrit 30 fichiers, comme une simulation de reference, et reproduit
la sequence d'un ecrivain de semproxy :
  - fichier : open, write, close, stat (fichier .cpm des snapshots quantifies) ;
  - fichier+json : la meme chose, puis un petit fichier JSON de metadonnees
    (snapshots et slices binaires) ;
  - sans_close : open, write, chronometre arrete avant close (temps
    write_ms des images PPM), close hors chronometre.
Un makedirs precede chaque ecriture, comme dans semproxy. Les tailles
couvrent les fichiers du projet : slice (7,6 Ko), PPM (5 Ko), int8 (69 Ko),
snapshot float32 a L (276 Ko), et 1 Mo. Ordre melange, graine fixe.

Sortie : <out>/runs.csv (une ligne par serie de 30 fichiers), <out>/resume.csv
et <out>/env.json.
"""
import argparse
import os
import random
import shutil
import sys
import time
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tp3" / "benchmarks"))
import env_info  # noqa: E402

SIZES = {"5K": 5_043, "7.6K": 7_623, "69K": 68_961, "276K": 275_684, "1M": 1_048_576}
SEQUENCES = ("fichier", "fichier+json", "sans_close")
FILES = 30


def write_series(folder, size, sequence, durable):
    payload = os.urandom(size)
    meta = b'{"schema":"funtides.snapshot.v1","dtype":"<f4","count":68921,"step":0}\n'
    total = 0.0
    for k in range(FILES):
        start = time.perf_counter()
        os.makedirs(folder, exist_ok=True)
        path = folder / f"f_{k:06d}.bin"
        fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o644)
        os.write(fd, payload)
        if sequence == "sans_close":
            total += time.perf_counter() - start
            if durable:
                os.fsync(fd)
            os.close(fd)
            continue
        if durable:
            os.fsync(fd)
        os.close(fd)
        os.stat(path)
        if sequence == "fichier+json":
            mpath = folder / f"f_{k:06d}.json"
            fd = os.open(mpath, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o644)
            os.write(fd, meta)
            if durable:
                os.fsync(fd)
            os.close(fd)
            os.stat(mpath)
        total += time.perf_counter() - start
    return total


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=ROOT / "tp1/benchmarks/results/ecriture")
    ap.add_argument("--runs", type=int, default=5)
    ap.add_argument("--warmups", type=int, default=1)
    ap.add_argument("--io-sync", nargs="+", default=["buffered", "fsync"], choices=["buffered", "fsync"])
    a = ap.parse_args()

    a.out = a.out.resolve()
    a.out.mkdir(parents=True, exist_ok=True)
    env_info.write(a.out / "env.json", sys.executable,
                   note=f"{a.warmups} chauffe + {a.runs} mesures par cas, {FILES} fichiers par serie, "
                        "ordre melange (graine 328)")
    cases = [(s, q, sync) for s in SIZES for q in SEQUENCES for sync in a.io_sync]
    rng = random.Random(328)
    schedule = [(w, rep, c) for w, count in ((True, a.warmups), (False, a.runs))
                for rep in range(1, count + 1) for c in rng.sample(cases, len(cases))]
    rows = []
    for warmup, rep, (size, sequence, sync) in schedule:
        folder = a.out / "donnees"
        shutil.rmtree(folder, ignore_errors=True)
        t = write_series(folder, SIZES[size], sequence, sync == "fsync")
        shutil.rmtree(folder, ignore_errors=True)
        rows.append(dict(taille=size, octets=SIZES[size], sequence=sequence, io_sync=sync,
                         run=rep, warmup=int(warmup), temps_s=t, par_fichier_ms=t / FILES * 1e3))
        print(f"{'chauffe' if warmup else f'mesure {rep}'} {size} {sequence} {sync}: "
              f"{t / FILES * 1e3:.2f} ms par fichier", flush=True)
    raw = pd.DataFrame(rows)
    raw.to_csv(a.out / "runs.csv", index=False)
    kept = raw[raw.warmup == 0]
    summary = kept.groupby(["io_sync", "sequence", "taille", "octets"])["par_fichier_ms"] \
                  .agg(["median", "min", "max"]).reset_index().sort_values(["io_sync", "sequence", "octets"])
    summary.to_csv(a.out / "resume.csv", index=False)
    print(summary.round(3).to_string(index=False))


if __name__ == "__main__":
    main()

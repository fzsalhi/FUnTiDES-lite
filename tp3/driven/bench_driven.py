#!/usr/bin/env python3
"""Sorties pilotees (TP3, partie 3, piste 2) : compare plusieurs strategies
d'ecriture des snapshots a la sortie reguliere "tous les k pas".

Pour chaque scenario : un run de semproxy avec --insitu-extra driven, puis
lecture du resume de fin de run et du journal des decisions (--driven-file).

Sorties dans --out :
  <scenario>/            snapshots, semproxy.log, driven.csv
  resume.csv             une ligne par scenario
  driven_decisions.png   max|p| dans la ROI au cours du temps + snapshots ecrits

Exemple (depuis la racine du depot) :
  python3 tp3/driven/bench_driven.py --out driven_S
  python3 tp3/driven/bench_driven.py --out driven_M --mesh 40 --interval 20
"""
import argparse
import re
import shutil
import subprocess
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]


def scenarios(a):
    """(nom, options en plus de --insitu-extra driven)."""
    roi = ["--driven-roi", a.roi]
    stop = ["--driven-stop", str(a.stop), "--driven-patience", str(a.patience),
            "--driven-check", str(a.check)]
    out = [
        ("regulier", []),
        # region d'interet : on n'ecrit que les noeuds de la boite
        ("roi", roi),
        # evenement : rien n'est ecrit tant que l'onde n'est pas dans la ROI
        ("evenement", roi + ["--driven-trigger", str(a.trigger)]),
    ]
    # frequence adaptative : l'intervalle regulier devient un ecart MAX
    for c in a.change:
        out.append((f"adaptatif_{c:g}", ["--driven-change", str(c),
                                         "--snap-time-interval", str(a.max_gap)]))
    out += [
        # arret anticipe quand l'onde est passee dans la ROI
        ("arret_roi", roi + ["--driven-trigger", str(a.trigger)] + stop),
        # piege : meme critere sur tout le domaine -> l'amplitude decroit avec
        # la distance (1/r) et la simulation s'arrete avant que l'onde
        # n'atteigne la zone d'interet
        ("arret_global", stop),
        ("combine", roi + ["--driven-trigger", str(a.trigger),
                           "--driven-change", str(a.change[0]),
                           "--snap-time-interval", str(a.max_gap)] + stop),
    ]
    return out


def parse_log(text):
    r = {}
    m = re.search(r"Driven outputs : (\d+) snapshots written \((\d+) with one every (\d+) steps\), "
                  r"(\d+) bytes, ROI = (\d+) nodes", text)
    if m:
        r.update(snapshots=int(m[1]), snapshots_regulier=int(m[2]), octets=int(m[4]),
                 noeuds_roi=int(m[5]))
    m = re.search(r"Driven outputs : (\d+) checks, indicators ([\d.eE+-]+) ms \(([\d.eE+-]+) ms/check\)"
                  r"(?:, early stop at step (\d+) / (\d+))?", text)
    if m:
        r.update(verifications=int(m[1]), indicateurs_ms=float(m[2]), ms_par_verif=float(m[3]),
                 arret_au_pas=int(m[4]) if m[4] else None)
    m = re.search(r"Elapsed Kernel Time : ([\d.eE+-]+)", text)
    if m:
        r["calcul_s"] = float(m[1])
    m = re.search(r"Elapsed TotalExe Time : ([\d.eE+-]+)", text)
    if m:
        r["total_s"] = float(m[1])
    m = re.search(r"Elapsed Save Time : ([\d.eE+-]+)", text)
    if m:
        r["ecriture_s"] = float(m[1])
    return r


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--exe", default=str(ROOT / "build-openmp/bin/semproxy"))
    ap.add_argument("--out", default="driven_runs")
    ap.add_argument("--mesh", type=int, default=20, help="elements par direction (S=20, M=40, L=50)")
    ap.add_argument("--timemax", type=float, default=3.0)
    ap.add_argument("--sponge", type=float, default=400, help="bords absorbants (m), pour que l'onde sorte")
    ap.add_argument("--interval", type=int, default=10, help="k de la sortie reguliere")
    ap.add_argument("--roi", default="1500:2000,1500:2000,1500:2000", help="region d'interet x0:x1,y0:y1,z0:z1")
    ap.add_argument("--trigger", type=float, default=0.005, help="seuil d'evenement sur max|p| dans la ROI")
    ap.add_argument("--change", type=float, nargs="+", default=[0.05, 0.2, 0.5],
                    help="seuils adaptatifs sur max|p - p_dernier| (un scenario par valeur)")
    ap.add_argument("--max-gap", type=int, default=50, help="ecart max entre deux snapshots en adaptatif")
    ap.add_argument("--stop", type=float, default=0.2, help="arret si max|p| < stop * pic")
    ap.add_argument("--patience", type=int, default=10)
    ap.add_argument("--check", type=int, default=1, help="verification tous les N pas (scenario arret)")
    ap.add_argument("--only", nargs="*", help="ne lancer que ces scenarios")
    a = ap.parse_args()

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    base = ["--ex", str(a.mesh), "--ey", str(a.mesh), "--ez", str(a.mesh),
            "--timemax", str(a.timemax), "--auto-dt", "--quiet",
            "--boundaries-size", str(a.sponge), "--is-snapshots",
            "--snap-time-interval", str(a.interval), "--insitu-extra", "driven"]
    rows = []
    for name, extra in scenarios(a):
        if a.only and name not in a.only:
            continue
        d = out / name
        shutil.rmtree(d, ignore_errors=True)
        d.mkdir(parents=True)
        cmd = [a.exe] + base + extra + ["--snap-folder", str(d / "snaps"),
                                        "--driven-file", str(d / "driven.csv")]
        print(">>>", name, " ".join(extra))
        res = subprocess.run(cmd, capture_output=True, text=True)
        (d / "semproxy.log").write_text(res.stdout + res.stderr)
        if res.returncode != 0:
            raise SystemExit(f"echec de {name}, voir {d / 'semproxy.log'}")
        r = dict(scenario=name, options=" ".join(extra), **parse_log(res.stdout))
        rows.append(r)

    df = pd.DataFrame(rows)
    ref = df.loc[df.scenario == "regulier"]
    if len(ref):
        o0 = ref.octets.iloc[0]
        df["octets_vs_regulier_%"] = 100 * df.octets / o0
    if "calcul_s" in df and "verifications" in df:
        df["cout_indicateurs_%"] = 100 * df.indicateurs_ms / 1000 / df.calcul_s
    df.to_csv(out / "resume.csv", index=False)
    cols = [c for c in ["scenario", "snapshots", "octets", "octets_vs_regulier_%",
                        "arret_au_pas", "calcul_s", "ms_par_verif", "cout_indicateurs_%"] if c in df]
    with pd.option_context("display.width", 200, "display.max_columns", 20):
        print()
        print(df[cols].to_string(index=False, float_format=lambda x: f"{x:.3g}"))
    plot(out, [r["scenario"] for r in rows], a)


def plot(out, names, a):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(len(names), 1, figsize=(9, 2.1 * len(names)), sharex=True)
    if len(names) == 1:
        axes = [axes]
    for ax, name in zip(axes, names):
        d = pd.read_csv(out / name / "driven.csv")
        ax.semilogy(d.time_s, d.roi_max.clip(lower=1e-6), color="0.3", lw=1, label="max|p| (ROI)")
        w = d[d.written == 1]
        ax.vlines(w.time_s, 1e-6, 2, color="tab:blue", lw=0.8, alpha=0.6, label="snapshot ecrit")
        s = d[d.reason == "stop"]
        if len(s):
            ax.axvline(s.time_s.iloc[0], color="tab:red", lw=1.5, label="arret anticipe")
        if name in ("evenement", "arret_roi", "combine"):
            ax.axhline(a.trigger, color="tab:orange", ls="--", lw=1, label="seuil evenement")
        ax.set_ylim(1e-6, 2)
        ax.set_ylabel("max|p|")
        ax.set_title(f"{name} : {len(w)} snapshots", fontsize=9, loc="left")
        ax.legend(fontsize=7, loc="lower right")
    axes[-1].set_xlabel("temps (s)")
    fig.tight_layout()
    fig.savefig(out / "driven_decisions.png", dpi=130)
    print(f"\nfigure : {out / 'driven_decisions.png'}")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Sorties pilotees : compare plusieurs strategies d'ecriture des snapshots
a la sortie reguliere "tous les k pas".

Resultats :
  * decisions (nombre de snapshots, octets, pas d'arret), comparees entre
    repetitions ;
  * temps par phase (calcul, ecriture, fsync, indicateurs) lus dans le JSON
    --metrics-file : --repeat executions par scenario, premiere execution
    ecartee si --repeat > 1, mediane / min / max.

Par defaut, configuration de reference du projet : S = 10 elements par
direction, dt = 0,001 s fixe, timemax = 1,5 s, un snapshot tous les 50 pas.
Sur cette duree l'onde est encore dans la ROI a la fin du calcul : les
scenarios d'arret anticipe ne s'arretent pas. Pour etudier les decisions
d'arret, allonger la simulation (par exemple --mesh 20 --dt 0 --timemax 3).

Scenarios : sans_traitement (snapshots tous les k pas, sans --insitu-extra),
regulier (mode pilote sans seuil : memes snapshots, avec le calcul des
indicateurs), roi, evenement, adaptatif_<tol>, arret_roi, arret_global,
combine.

Sorties dans --out :
  env.json               machine, GPU, systeme de fichiers, commit, compilation
  runs.csv               une ligne par execution
  resume.csv             une ligne par scenario : decisions + temps (mediane, min, max)
  <scenario>/driven.csv  journal des decisions (premiere execution)
  driven_decisions.png   max|p| dans la ROI au cours du temps et snapshots ecrits
Les snapshots sont supprimes apres chaque execution, sauf avec --keep-snaps ;
leur volume est mesure par semproxy avant suppression.
"""
import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tp3" / "benchmarks"))
import env_info  # noqa: E402

# temps lus dans --metrics-file (secondes) et volumes (octets)
TIME_KEYS = ["total_s", "run_s", "compute_s", "snapshot_write_s", "fsync_s", "other_processing_s"]


def scenarios(a):
    """(nom, options en plus de la base ; None = sans --insitu-extra)."""
    roi = ["--driven-roi", a.roi]
    stop = ["--driven-stop", str(a.stop), "--driven-patience", str(a.patience),
            "--driven-check", str(a.check)]
    out = [
        # reference : sortie reguliere classique, aucun traitement pilote
        ("sans_traitement", None),
        # mode pilote sans seuil : memes snapshots, + cout des indicateurs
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
        # meme critere sur tout le domaine : l'amplitude decroit avec la
        # distance (1/r), l'arret survient avant l'arrivee dans la ROI
        ("arret_global", stop),
        ("combine", roi + ["--driven-trigger", str(a.trigger),
                           "--driven-change", str(a.change[0]),
                           "--snap-time-interval", str(a.max_gap)] + stop),
    ]
    return out


def driven_stats(csv):
    """Decisions lues dans le journal --driven-file."""
    if not csv.exists():
        return {}
    d = pd.read_csv(csv)
    stop = d[d.reason == "stop"]
    return dict(snapshots=int(d.written.sum()), verifications=len(d),
                arret_au_pas=int(stop.step.iloc[0]) if len(stop) else None)


def run_one(a, base, name, extra, sync, rep):
    d = Path(a.out) / name
    snaps = d / f"snaps_{sync}_{rep}"
    shutil.rmtree(snaps, ignore_errors=True)
    metrics = d / f"metrics_{sync}_{rep}.json"
    cmd = [a.exe] + base + ["--io-sync", sync, "--snap-folder", str(snaps),
                            "--metrics-file", str(metrics)]
    if extra is not None:
        cmd += ["--insitu-extra", "driven"] + extra + ["--driven-file", str(d / f"driven_{sync}_{rep}.csv")]
    res = subprocess.run(cmd, capture_output=True, text=True)
    (d / f"semproxy_{sync}_{rep}.log").write_text(res.stdout + res.stderr)
    if res.returncode != 0:
        raise SystemExit(f"echec de {name} ({sync}, rep {rep}), voir {d}/semproxy_{sync}_{rep}.log")
    m = json.loads(metrics.read_text())
    row = dict(scenario=name, io_sync=sync, rep=rep, steps=m.get("steps"),
               snapshot_bytes=m.get("snapshot_bytes"), snapshot_count=m.get("snapshot_count"),
               **{k: m.get(k) for k in TIME_KEYS})
    # cout des indicateurs, lu dans le resume de fin de run (ms)
    for line in res.stdout.splitlines():
        if "indicators" in line and "ms (" in line:
            row["indicateurs_s"] = float(line.split("indicators")[1].split("ms")[0]) / 1000
    if extra is not None:
        row.update(driven_stats(d / f"driven_{sync}_{rep}.csv"))
    else:
        row["snapshots"] = m.get("snapshot_count")
    if not a.keep_snaps:
        shutil.rmtree(snaps, ignore_errors=True)
    return row


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--exe", default=str(ROOT / "build-openmp/bin/semproxy"))
    ap.add_argument("--out", default="driven_runs")
    ap.add_argument("--mesh", type=int, default=10, help="elements par direction (S=10, M=15, L=20)")
    ap.add_argument("--timemax", type=float, default=1.5)
    ap.add_argument("--dt", type=float, default=0.001, help="pas de temps (s) ; 0 = --auto-dt (CFL)")
    ap.add_argument("--sponge", type=float, default=400, help="epaisseur des bords absorbants (m)")
    ap.add_argument("--taper-delta", type=float, default=0.015,
                    help="largeur (m) de la gaussienne d'amortissement ; 0,015 (defaut de semproxy) n'amortit que les noeuds du bord")
    ap.add_argument("--interval", type=int, default=50, help="k de la sortie reguliere")
    ap.add_argument("--roi", default="1500:2000,1500:2000,1500:2000", help="region d'interet x0:x1,y0:y1,z0:z1")
    ap.add_argument("--trigger", type=float, default=0.005, help="seuil d'evenement sur max|p| dans la ROI")
    ap.add_argument("--change", type=float, nargs="+", default=[0.05, 0.2, 0.5],
                    help="seuils adaptatifs sur max|p - p_dernier| (un scenario par valeur)")
    ap.add_argument("--max-gap", type=int, default=250, help="ecart max entre deux snapshots en adaptatif")
    ap.add_argument("--stop", type=float, default=0.2, help="arret si max|p| < stop * pic")
    ap.add_argument("--patience", type=int, default=100, help="verifications consecutives sous le seuil")
    ap.add_argument("--check", type=int, default=1, help="verification tous les N pas (scenarios d'arret)")
    ap.add_argument("--repeat", type=int, default=1,
                    help="executions par scenario (la 1re est ecartee si > 1)")
    ap.add_argument("--io-sync", nargs="+", default=["buffered"], choices=["buffered", "fsync"],
                    help="temps vu par l'application (buffered) et/ou temps de persistance (fsync)")
    ap.add_argument("--keep-snaps", action="store_true", help="conserver les snapshots")
    ap.add_argument("--only", nargs="*", help="ne lancer que ces scenarios")
    ap.add_argument("--panels", nargs="*", help="scenarios traces dans la figure (defaut : tous)")
    ap.add_argument("--plot-only", action="store_true", help="refaire la figure a partir des journaux de --out")
    a = ap.parse_args()
    if a.plot_only:
        plot(Path(a.out), [n for n, e in scenarios(a) if e is not None], a)
        return

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    base = ["--ex", str(a.mesh), "--ey", str(a.mesh), "--ez", str(a.mesh),
            "--timemax", str(a.timemax), "--quiet",
            "--boundaries-size", str(a.sponge), "--taper-delta", str(a.taper_delta), "--is-snapshots",
            "--snap-time-interval", str(a.interval)]
    base += ["--dt", str(a.dt)] if a.dt > 0 else ["--auto-dt"]
    nature = ("temps : %d executions par scenario%s ; io-sync %s" %
              (a.repeat, ", 1re ecartee (echauffement)" if a.repeat > 1 else
               "", "/".join(a.io_sync)))
    env_info.write(out / "env.json", a.exe, note=nature,
                   config={"mesh": a.mesh, "timemax": a.timemax, "dt": a.dt or "auto", "sponge_m": a.sponge, "taper_delta_m": a.taper_delta,
                           "interval": a.interval, "roi": a.roi, "trigger": a.trigger,
                           "change": a.change, "max_gap": a.max_gap, "stop": a.stop,
                           "patience": a.patience, "check": a.check, "repeat": a.repeat})
    print(nature)

    rows = []
    todo = [(n, e) for n, e in scenarios(a) if not a.only or n in a.only]
    for name, extra in todo:
        (out / name).mkdir(parents=True, exist_ok=True)
        for sync in a.io_sync:
            for rep in range(a.repeat):
                print(f">>> {name} [{sync}] {rep + 1}/{a.repeat}", flush=True)
                rows.append(run_one(a, base, name, extra, sync, rep))
        # journal de la 1re execution sous un nom stable (figure)
        first = out / name / f"driven_{a.io_sync[0]}_0.csv"
        if first.exists():
            shutil.copy(first, out / name / "driven.csv")

    raw = pd.DataFrame(rows)
    raw.to_csv(out / "runs.csv", index=False)
    summary = summarize(raw, a.repeat)
    summary.to_csv(out / "resume.csv", index=False)
    show(summary, a.repeat)
    plot(out, [n for n, e in todo if e is not None], a)


def summarize(raw, repeat):
    """Decisions (verifiees identiques entre repetitions) + temps mediane/min/max."""
    out = []
    for (name, sync), g in raw.groupby(["scenario", "io_sync"], sort=False):
        # Decisions : egalite stricte. Octets : tolerance relative, car l'ordre des
        # additions paralleles (OpenMP / GPU) change les derniers chiffres de
        # quelques valeurs, donc la longueur du CSV texte, d'une execution a l'autre.
        for col in ("snapshots", "arret_au_pas"):
            if col in g and g[col].nunique(dropna=False) > 1:
                print(f"{col} different entre repetitions : {name} [{sync}]")
        b = g.snapshot_bytes.astype(float)
        if b.max() > 0 and (b.max() - b.min()) / b.max() > 1e-4:
            print(f"octets ecrits differents de plus de 0,01 % entre repetitions : {name} [{sync}]")
        t = g[g.rep > 0] if repeat > 1 else g      # 1re execution ecartee
        r = dict(scenario=name, io_sync=sync, n_mesures=len(t),
                 snapshots=g.snapshots.iloc[0], octets=g.snapshot_bytes.iloc[0],
                 arret_au_pas=g.arret_au_pas.iloc[0] if "arret_au_pas" in g else None,
                 pas=g.steps.iloc[0])
        for k in TIME_KEYS + ["indicateurs_s"]:
            if k in t and t[k].notna().any():
                r[f"{k}_med"] = t[k].median()
                r[f"{k}_min"] = t[k].min()
                r[f"{k}_max"] = t[k].max()
        out.append(r)
    s = pd.DataFrame(out)
    for sync in s.io_sync.unique():
        ref = s[(s.io_sync == sync) & (s.scenario == "regulier")]
        if len(ref):
            s.loc[s.io_sync == sync, "octets_vs_regulier_%"] = 100 * s.octets / ref.octets.iloc[0]
    if "indicateurs_s_med" in s:
        s["cout_indicateurs_%"] = 100 * s.indicateurs_s_med / s.compute_s_med
    return s


def show(s, repeat):
    cols = [c for c in ["scenario", "io_sync", "snapshots", "octets_vs_regulier_%", "arret_au_pas",
                        "compute_s_med", "compute_s_min", "compute_s_max", "snapshot_write_s_med",
                        "fsync_s_med", "cout_indicateurs_%"] if c in s]
    with pd.option_context("display.width", 220, "display.max_columns", 20):
        print()
        print(s[cols].to_string(index=False, float_format=lambda x: f"{x:.3g}"))


def plot(out, names, a):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    names = [n for n in names if (out / n / "driven.csv").exists()]
    if not names:
        return
    if a.panels:
        names = [n for n in a.panels if n in names]
    fig, axes = plt.subplots(len(names), 1, figsize=(9, 2.1 * len(names)), sharex=True)
    if len(names) == 1:
        axes = [axes]
    with_roi = {n for n, e in scenarios(a) if e and "--driven-roi" in e}
    for ax, name in zip(axes, names):
        d = pd.read_csv(out / name / "driven.csv")
        where = "ROI" if name in with_roi else "domaine"
        ax.semilogy(d.time_s, d.roi_max.clip(lower=1e-6), color="0.3", lw=1, label=f"max|p| ({where})")
        w = d[d.written == 1]
        ax.vlines(w.time_s, 1e-6, 2, color="tab:blue", lw=0.8, alpha=0.6, label="snapshot ecrit")
        s = d[d.reason == "stop"]
        if len(s):
            ax.axvline(s.time_s.iloc[0], color="tab:red", lw=1.5, label="arret anticipe")
        if name in ("evenement", "arret_roi", "combine"):
            ax.axhline(a.trigger, color="tab:orange", ls="--", lw=1, label="seuil evenement")
        ax.set_ylim(1e-6, 2)
        ax.set_ylabel("max|p|", fontsize=11)
        ax.tick_params(labelsize=10)
        ax.set_title(f"{name} : {len(w)} snapshots", fontsize=11, loc="left")
        ax.legend(fontsize=9, loc="lower right")
    axes[-1].set_xlabel("temps (s)", fontsize=11)
    fig.tight_layout()
    fig.savefig(out / "driven_decisions.png", dpi=130)
    print(f"\nfigure : {out / 'driven_decisions.png'}")


if __name__ == "__main__":
    main()

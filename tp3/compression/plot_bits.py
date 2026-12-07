#!/usr/bin/env python3
"""A partir de combien de bits la quantification change-t-elle les conclusions ?

Lit les dossiers produits par run_tp2_quant.sh (un par taille de maillage) et
trace, en fonction du nombre de bits N :
  (a) l'erreur de quantification brute max (normalisee par max|p|), avec la
      borne theorique 1 / (2 (2^(N-1) - 1)) ;
  (b) l'erreur relative max sur l'energie sum p^2 (analyse TP2) ;
  (c) l'ecart max du rayon du front d'onde (analyse TP2), en m ;
  (d) l'ecart sur la vitesse du front |dv/v| (analyse TP2), en %.
Le f16 (16 bits, format flottant) est un point a part, en marqueur creux.

Exemple (depuis la racine du depot) :
  python3 tp3/compression/plot_bits.py quant_S quant_M quant_L -o bits_vs_conclusions.png
  python3 tp3/compression/plot_bits.py quant_S quant_S_global --labels "S par snapshot" "S global"
Ecrit aussi <sortie>.csv : les valeurs tracees (vue tableau).
"""
import argparse
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

# Palette categorielle validee (dataviz, ordre fixe) + marqueur par serie
COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600"]
MARKERS = ["o", "s", "^", "D"]
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"


def load(d):
    s = np.atleast_1d(np.genfromtxt(d / "snapshots_stats.csv", delimiter=",", names=True))
    w = json.loads((d / "wavefront.json").read_text())
    return s, w


def metrics(folder):
    """Une ligne par mode : erreurs brutes + ecarts des conclusions TP2."""
    folder = Path(folder)
    s0, w0 = load(folder / "results_ref")
    e0 = s0["energy"]
    v0 = w0["fit"].get("velocity")
    err = pd.read_csv(folder / "erreurs.csv").set_index("mode") if (folder / "erreurs.csv").exists() else None
    rows = []
    for d in sorted(folder.glob("results_*")):
        mode = d.name[len("results_"):]
        if mode == "ref" or not (d / "wavefront.json").exists():
            continue
        m = re.fullmatch(r"int(\d+)", mode)
        if not (m or mode == "f16"):
            continue
        s, w = load(d)
        n = min(len(s0), len(s))
        ok = e0[:n] > 1e-12 * e0.max()
        v = w["fit"].get("velocity")
        rows.append(dict(
            mode=mode,
            bits=int(m[1]) if m else 16,
            f16=mode == "f16",
            rmse_norm=err.loc[mode, "rmse_norm_moyen"] if err is not None and mode in err.index else np.nan,
            max_err_norm=err.loc[mode, "max_abs_norm_max"] if err is not None and mode in err.index else np.nan,
            err_energie_pct=100 * (np.abs(s["energy"][:n] - e0[:n])[ok] / e0[:n][ok]).max(),
            err_front_m=np.abs(s["r_front"][:n] - s0["r_front"][:n]).max(),
            err_vitesse_pct=abs(100 * (v - v0) / v0) if (v is not None and v0) else np.nan,
            n_points_fit=w["fit"].get("n_points_fit"),
        ))
    return pd.DataFrame(rows).sort_values(["f16", "bits"])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("dirs", nargs="+", help="dossiers de run_tp2_quant.sh (quant_S quant_M ...)")
    ap.add_argument("--labels", nargs="+", help="noms des series (defaut : S, M, L tires du nom)")
    ap.add_argument("-o", "--output", default="bits_vs_conclusions.png")
    ap.add_argument("--seuil-vitesse", type=float, default=1.0,
                    help="ecart de vitesse juge acceptable, en %% (ligne indicative)")
    a = ap.parse_args()
    labels = a.labels or [re.sub(r"^quant_", "", Path(d).name) for d in a.dirs]
    if len(labels) != len(a.dirs):
        raise SystemExit("autant de --labels que de dossiers")
    if len(a.dirs) > len(COLORS):
        raise SystemExit(f"au plus {len(COLORS)} series")

    data = []
    for d, lab in zip(a.dirs, labels):
        df = metrics(d)
        df.insert(0, "serie", lab)
        data.append(df)
    allm = pd.concat(data, ignore_index=True)
    out = Path(a.output)
    allm.to_csv(out.with_suffix(".csv"), index=False)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.size": 9, "axes.edgecolor": TEXT2, "axes.labelcolor": TEXT,
                         "xtick.color": TEXT2, "ytick.color": TEXT2, "axes.titlecolor": TEXT})
    fig, axes = plt.subplots(2, 2, figsize=(11, 7.6), sharex=True)
    panels = [
        ("max_err_norm", "(a) Erreur de quantification max (/ max|p|)", True, ""),
        ("err_energie_pct", "(b) Erreur max sur l'énergie Σp² (%)", True, ""),
        ("err_front_m", "(c) Écart max du rayon du front (m)", False, ""),
        ("err_vitesse_pct", "(d) Écart sur la vitesse du front |Δv/v| (%)", False, ""),
    ]
    bits_all = sorted(allm.loc[~allm.f16, "bits"].unique())
    f16_x = max(bits_all) + 1.2

    for ax, (col, title, logy, _) in zip(axes.flat, panels):
        for i, df in enumerate(data):
            q = df[~df.f16]
            ax.plot(q.bits, q[col], color=COLORS[i], marker=MARKERS[i], ms=7, lw=2,
                    mec="white", mew=1.2, label=f"{labels[i]} (intN)", zorder=3)
            f = df[df.f16]
            if len(f):
                ax.plot([f16_x + 0.25 * (i - 1)], f[col], ls="none", marker=MARKERS[i], ms=8,
                        mfc="white", mec=COLORS[i], mew=2, zorder=3,
                        label=f"{labels[i]} (f16)" if col == "max_err_norm" else None)
            # etiquette directe a gauche du premier point (le plus petit N)
            if len(q) and col == "err_vitesse_pct":
                ax.annotate(labels[i], (q.bits.iloc[0], q[col].iloc[0]), textcoords="offset points",
                            xytext=(-9, 0), ha="right", va="center", color=TEXT, fontsize=8)
        if col in ("err_front_m", "err_vitesse_pct"):
            # zone ou les conclusions sont identiques a la reference pour toutes les series
            q = allm[~allm.f16]
            same = sorted(b for b in bits_all
                          if (q.loc[q.bits >= b, ["err_front_m", "err_vitesse_pct"]].fillna(0) == 0).all().all())
            if same:
                ax.axvspan(same[0] - 0.5, f16_x + 0.7, color="#efefef", zorder=0, lw=0)
                ax.annotate(f"N ≥ {same[0]} : conclusions\nidentiques à la référence",
                            (same[0] - 0.3, 0.55), xycoords=("data", "axes fraction"),
                            color=TEXT2, fontsize=8)
        if col == "max_err_norm":
            n = np.linspace(min(bits_all), max(bits_all), 100)
            ax.plot(n, 1 / (2 * (2 ** (n - 1) - 1)), color=TEXT, ls=(0, (3, 3)), lw=1, zorder=4,
                    label="borne théorique 1/(2(2^(N-1)-1))")
        if col == "err_vitesse_pct":
            ax.axhline(a.seuil_vitesse, color=TEXT2, ls=":", lw=1)
            ax.annotate(f"{a.seuil_vitesse:g} % (indicatif)", (max(bits_all), a.seuil_vitesse),
                        textcoords="offset points", xytext=(-4, 4), ha="right", color=TEXT2, fontsize=8)
        if logy:
            ax.set_yscale("log")
        else:
            ax.set_ylim(bottom=0)
        ax.set_title(title, loc="left", fontsize=10)
        ax.grid(True, color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)

    for ax in axes.flat:
        ax.set_xlim(min(bits_all) - 1.3, f16_x + 0.7)
    for ax in axes[1]:
        ax.set_xticks(bits_all + [f16_x])
        ax.set_xticklabels([f"{b}\n÷{32 / b:.3g}" for b in bits_all] + ["f16\n÷2"])
        ax.set_xlabel("nombre de bits N   (et facteur de réduction du volume, 32/N)")
    axes[0, 0].legend(fontsize=7.5, frameon=False, loc="lower left")
    fig.suptitle("Quantification : erreur brute et effet sur les conclusions de l'analyse TP2",
                 x=0.01, ha="left", fontsize=12, color=TEXT)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(out, dpi=150)
    print(f"figure : {out}\nvaleurs : {out.with_suffix('.csv')}")
    with pd.option_context("display.width", 160):
        print(allm[["serie", "mode", "rmse_norm", "err_energie_pct", "err_front_m",
                    "err_vitesse_pct", "n_points_fit"]].to_string(index=False, float_format=lambda x: f"{x:.3g}"))


if __name__ == "__main__":
    main()

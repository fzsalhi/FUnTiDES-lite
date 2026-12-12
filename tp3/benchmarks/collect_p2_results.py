#!/usr/bin/env python3
"""Rassemble les donnees brutes de la personne 2 (quantification, sorties
pilotees) dans tp3/results/p2/, pour les versionner (annexe "Methodologie de
mesure", section 8 : donnees brutes + script de chaque figure).

Ne copie que les petits fichiers (CSV, JSON, TXT, PNG) : jamais les snapshots
ni les .cpm. Si un dossier n'a pas d'env.json (resultats produits avant que les
scripts ne l'ecrivent), un env.json est cree avec la mention "releve a
posteriori".

Exemple (depuis la racine du depot) :
  python3 tp3/benchmarks/collect_p2_results.py quant_S quant_M quant_L quant_S_global \
      driven_S driven_M --figures bits_vs_conclusions.png bornes.png
"""
import argparse
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))
import env_info  # noqa: E402

KEEP = {".csv", ".json", ".txt", ".png"}


def wanted(rel):
    """Fichiers a garder, relatifs au dossier de resultats."""
    parts = rel.parts
    if rel.suffix not in KEEP:
        return False
    if any(p.startswith(("snaps", "compressed")) for p in parts[:-1]):   # dossiers seulement
        return False
    name = rel.name
    if name.startswith("snapshot_it_") or name.startswith("coords"):
        return False
    if parts[0].startswith("run_"):
        return name == "compress_stats.csv"          # stats de quantification seulement
    return True


def collect(src, dest, exe):
    src, dest = Path(src), Path(dest)
    n = size = 0
    for f in sorted(src.rglob("*")):
        if f.is_file():
            rel = f.relative_to(src)
            if wanted(rel):
                (dest / rel).parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(f, dest / rel)
                n += 1
                size += f.stat().st_size
    if not (dest / "env.json").exists():
        env_info.write(dest / "env.json", exe,
                       note="releve a posteriori (resultats produits avant l'ecriture automatique "
                            "d'env.json) : meme machine, commit au moment de la collecte")
    return n, size


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("dirs", nargs="+", help="dossiers de resultats (quant_*, driven_*)")
    ap.add_argument("--figures", nargs="*", default=[], help="figures et leur CSV a copier aussi")
    ap.add_argument("--dest", default=str(ROOT / "tp3/results/p2"))
    ap.add_argument("--exe", default=str(ROOT / "build-openmp/bin/semproxy"))
    a = ap.parse_args()
    dest = Path(a.dest)
    for d in a.dirs:
        if not Path(d).is_dir():
            print(f"(absent) {d}")
            continue
        n, size = collect(d, dest / Path(d).name, a.exe)
        print(f"{d:<18} -> {dest / Path(d).name}  {n} fichiers, {size / 1e6:.1f} Mo")
    for fig in a.figures:
        for f in (Path(fig), Path(fig).with_suffix(".csv")):
            if f.exists():
                (dest / "figures").mkdir(parents=True, exist_ok=True)
                shutil.copy2(f, dest / "figures" / f.name)
                print(f"{str(f):<18} -> {dest / 'figures' / f.name}")
    print("\npuis : git add tp3/results/p2 && git status   (verifier qu'aucun gros fichier n'est ajoute)")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Extrapolation a 19 milliards de noeuds : volumes mesures a L (campagne TP2), debits de calcul
et de reduction mesures au plus grand point XL (campagne tp2_xl_gpu_v2)."""

import argparse
import csv
import statistics
from pathlib import Path

HERE = Path(__file__).resolve().parent
TARGET_NODES = 19e9
ORDER = 2
SNAPSHOTS_PHYSICAL = 30
STEP_INTERVAL = 50
PRESSURE_BYTES = 4
COORDINATE_BYTES = 12
GPU_BANDWIDTH = 360e9  # octets/s, bande passante memoire constructeur de la RTX 4000 Ada
XL_SIZE = "XL120"
RATES = [("NFS mesure (petits fichiers)", None), ("NFS 1 Gb/s sature", 100e6), ("FS parallele HPC", 100e9)]


def median(rows, mode, key, size="L"):
    values = [float(r[key]) for r in rows if r["mode"] == mode and r["size"] == size and r[key] != ""]
    return statistics.median(values)


def human_bytes(value):
    for unit in ("o", "Ko", "Mo", "Go", "To", "Po"):
        if value < 1000:
            return f"{value:.3g} {unit}"
        value /= 1000
    return f"{value:.3g} Eo"


def human_time(seconds):
    if seconds < 1:
        return f"{seconds * 1000:.3g} ms"
    if seconds < 120:
        return f"{seconds:.3g} s"
    if seconds < 7200:
        return f"{seconds / 60:.3g} min"
    if seconds < 172800:
        return f"{seconds / 3600:.3g} h"
    return f"{seconds / 86400:.3g} j"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=HERE / "results")
    parser.add_argument("--xl", type=Path, default=HERE / "results" / "tp2_xl_gpu_v2.csv")
    parser.add_argument("--out", type=Path, default=HERE / "plots" / "extrapolation_19e9.csv")
    args = parser.parse_args()

    rows = {}
    for sync in ("buffered", "fsync"):
        with open(args.results / f"tp2_{sync}_gpu.csv", newline="") as handle:
            rows[sync] = list(csv.DictReader(handle))
    gpu = rows["buffered"]
    with open(args.xl, newline="") as handle:
        xl = list(csv.DictReader(handle))

    nodes = median(gpu, "baseline", "nodes")
    elements = median(gpu, "baseline", "elements_per_axis")
    steps = median(gpu, "baseline", "steps")
    cfl_steps = median(gpu, "scaling_cfl", "steps")
    compute = median(gpu, "baseline", "compute_s")
    snap_bytes = median(gpu, "snapshot_adhoc", "snapshot_bytes")
    snap_count = median(gpu, "snapshot_adhoc", "snapshot_count")
    write_fsync = median(rows["fsync"], "snapshot_adhoc", "snapshot_write_s")
    slice_bytes = median(gpu, "visual_slice", "slice_bytes")
    slice_nodes = median(gpu, "visual_slice", "slice_nodes")
    slice_count = median(gpu, "visual_slice", "slice_count")
    stats_bytes = median(gpu, "snapshot_insitu_gpu", "stats_bytes")
    stats_compute = median(gpu, "snapshot_insitu_gpu", "stats_compute_s")
    trace_bytes = median(gpu, "sismo_adhoc", "receiver_trace_bytes")
    xl_nodes = median(xl, "baseline", "nodes", XL_SIZE)
    xl_steps = median(xl, "baseline", "steps", XL_SIZE)
    xl_compute = median(xl, "baseline", "compute_s", XL_SIZE)
    xl_stats = median(xl, "snapshot_insitu_gpu", "stats_compute_s", XL_SIZE)
    xl_stats_calls = median(xl, "snapshot_insitu_gpu", "stats_calls", XL_SIZE)

    target_edge = TARGET_NODES ** (1 / 3)
    target_elements = (target_edge - 1) / ORDER
    ratio = target_elements / elements
    target_steps = round(cfl_steps * ratio)
    seconds_per_node_step_l = compute / (nodes * steps)
    seconds_per_node_step = xl_compute / (xl_nodes * xl_steps)
    xl_stats_call = xl_stats / xl_stats_calls
    reduction_rate = 4 * xl_nodes / xl_stats_call
    bytes_per_node = snap_bytes / (snap_count * nodes)
    measured_rate = snap_bytes / write_fsync
    target_slice_nodes = target_edge ** 2
    stats_per_node_call = stats_compute / (nodes * snap_count)
    receivers = trace_bytes / (4 * steps)

    target_compute = TARGET_NODES * target_steps * seconds_per_node_step
    # Le pas 0 produit une sortie ; les coordonnees sont ecrites une seule fois.
    snapshots_steps = (target_steps + STEP_INTERVAL - 1) // STEP_INTERVAL

    def field_volume(count, field_nodes):
        return (PRESSURE_BYTES * count + COORDINATE_BYTES) * field_nodes

    volumes = [
        ("Snapshots complets, 1 tous les 0.05 s",
         field_volume(SNAPSHOTS_PHYSICAL, TARGET_NODES)),
        (f"Snapshots complets, 1 tous les {STEP_INTERVAL} pas",
         field_volume(snapshots_steps, TARGET_NODES)),
        ("Slices 2D (in situ)",
         field_volume(SNAPSHOTS_PHYSICAL, target_slice_nodes)),
        ("Statistiques in situ", stats_bytes),
        (f"Sismogrammes ({receivers:.0f} recepteurs)", receivers * 4 * target_steps),
        ("Sismogrammes (10 000 recepteurs)", 1e4 * 4 * target_steps),
    ]

    hypotheses = [
        ("Noeuds cibles", f"{TARGET_NODES:.3g}"),
        ("Elements par axe (ordre 2)", f"{target_elements:.0f} (L : {elements:.0f}, x{ratio:.1f})"),
        ("Pas de temps sous CFL (lineaire en N)", f"{target_steps} (L : {cfl_steps:.0f})"),
        ("Octets par noeud et par snapshot (mesure L)", f"{bytes_per_node:.2f}"),
        ("Format extrapole, hors petits JSON",
         "4 octets/pression/sortie + 12 octets/noeud de coordonnees une fois"),
        (f"Snapshots tous les {STEP_INTERVAL} pas (pas 0 inclus)", snapshots_steps),
        ("Debit de calcul GPU (mesure L, sous-occupe)", f"{1 / seconds_per_node_step_l:.3g} noeud-pas/s"),
        (f"Debit de calcul GPU (mesure {XL_SIZE}, retenu)", f"{1 / seconds_per_node_step:.3g} noeud-pas/s"),
        ("Debit d'ecriture fsync mesure (L)", f"{measured_rate / 1e6:.3g} Mo/s"),
        ("Cout des stats in situ mesure a L (domine par la latence)",
         f"{stats_per_node_call * 1e9:.3g} ns par noeud et par analyse, {1e6 * stats_compute / snap_count:.3g} us par analyse"),
        ("Bande passante memoire GPU (constructeur)", f"{GPU_BANDWIDTH / 1e9:.0f} Go/s"),
        (f"Cout d'une analyse statistique mesure a {XL_SIZE}",
         f"{1e3 * xl_stats_call:.3g} ms pour {xl_nodes:.3g} noeuds, soit {reduction_rate / 1e9:.3g} Go/s lus (retenu)"),
    ]
    print("Hypotheses")
    for name, value in hypotheses:
        print(f"  {name:<46} {value}")

    stats_call_bandwidth = 4 * TARGET_NODES / GPU_BANDWIDTH
    stats_call = 4 * TARGET_NODES / reduction_rate
    target_stats = SNAPSHOTS_PHYSICAL * stats_call
    stats_every_step = target_steps * stats_call
    print(f"\nCalcul sur 1 GPU equivalent : {human_time(target_compute)}"
          f" ; sur 1000 GPU (scalabilite parfaite) : {human_time(target_compute / 1000)}")
    print(f"Une analyse statistique (bande passante constructeur) : {human_time(stats_call_bandwidth)}")
    print(f"Une analyse statistique (debit mesure a {XL_SIZE}) : {human_time(stats_call)}")
    print(f"Stats in situ, {SNAPSHOTS_PHYSICAL} analyses : {human_time(target_stats)}"
          f" ({100 * target_stats / target_compute:.2g} % du calcul)")
    print(f"Stats in situ a chaque pas : {human_time(stats_every_step)}"
          f" ({100 * stats_every_step / target_compute:.2g} % du calcul)")

    table = []
    for name, volume in volumes:
        line = {"sortie": name, "volume_octets": f"{volume:.4g}", "volume": human_bytes(volume)}
        for rate_name, rate in RATES:
            line[f"ecriture {rate_name}"] = human_time(volume / (rate or measured_rate))
        table.append(line)

    print()
    header = list(table[0])
    print(" | ".join(header))
    for line in table:
        print(" | ".join(line[h] for h in header))

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=header, lineterminator="\n")
        writer.writeheader()
        writer.writerows(table)
    with open(args.out.with_name(args.out.stem + "_hypotheses.csv"), "w", newline="") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(["hypothese", "valeur"])
        writer.writerows(hypotheses)
        writer.writerow(["Calcul 1 GPU equivalent (s)", f"{target_compute:.4g}"])
        writer.writerow(["Une analyse statistique, bande passante constructeur (s)", f"{stats_call_bandwidth:.4g}"])
        writer.writerow([f"Une analyse statistique, debit mesure a {XL_SIZE} (s)", f"{stats_call:.4g}"])
        writer.writerow([f"Stats in situ, {SNAPSHOTS_PHYSICAL} analyses (s)", f"{target_stats:.4g}"])
        writer.writerow(["Stats in situ a chaque pas (s)", f"{stats_every_step:.4g}"])


if __name__ == "__main__":
    main()

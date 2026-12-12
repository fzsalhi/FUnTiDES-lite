"""TP1 figures on the ad-hoc workflow as a function of the problem size.

  workflow_steps.png       time of each step (stacked medians), CPU / GPU x CSV / binary
  io_share.png             share of I/O in compute + I/O, overhead of the outputs vs no output
  volume_extrapolation.png written volume vs number of nodes, linear fit extrapolated
  buffered_vs_fsync.png    write time with and without fsync (needs both campaigns)

Every value is the median of the measured runs; each figure also writes the
plotted values to a CSV file of the same name.
"""
import csv
import statistics
import subprocess
from collections import defaultdict
from pathlib import Path

TARGET_NODES = 19e9
BACKENDS = [("cpu", "CPU"), ("gpu", "GPU")]
FORMATS = [("csv", "CSV"), ("bin", "Binaire")]
COLORS = ["#4C72B0", "#DD8452", "#55A868", "#C44E52", "#8172B3", "#937860", "#9E9E9E"]

STEPS = [
    ("Initialisation", lambda r: f(r, "initial_s")),
    ("Calcul", lambda r: f(r, "compute_s")),
    ("Ecriture snapshots (fsync inclus)", lambda r: f(r, "snapshot_write_s")),
    ("Ecriture sismos (fsync inclus)", lambda r: f(r, "sismo_write_s")),
    ("Autre simulation", lambda r: f(r, "receiver_sample_s") + f(r, "other_processing_s")),
    ("Lecture", lambda r: f(r, "snapshot_read_s") + f(r, "sismo_read_s")),
    ("Analyse", lambda r: f(r, "snapshot_analysis_s") + f(r, "sismo_analysis_s")),
]
RENDER = lambda r: f(r, "snapshot_render_s") + f(r, "sismo_render_s")  # noqa: E731


def f(row, key):
    value = row.get(key, "")
    return float(value) if value not in ("", None) else 0.0


def write_time(row):
    return f(row, "snapshot_write_s") + f(row, "sismo_write_s")


def read_time(row):
    return f(row, "snapshot_read_s") + f(row, "sismo_read_s")


def q(text):
    return '"' + str(text).replace("\\", "\\\\").replace('"', '\\"') + '"'


def gnuplot(output, blocks, body, size="1500,950"):
    output.unlink(missing_ok=True)
    script = "\n".join(blocks) + f'''
set terminal pngcairo size {size} font "Sans,12" noenhanced
set output {q(output)}
{body}
unset multiplot
unset output
'''
    result = subprocess.run(["gnuplot"], input=script, text=True, capture_output=True)
    if result.returncode != 0:
        raise RuntimeError(f"Echec de gnuplot pour {output.name} :\n{result.stderr[-3000:]}")
    if not output.is_file() or output.stat().st_size == 0:
        raise RuntimeError(f"Graphique non genere : {output}")
    print(f"Graphique PNG : {output}")


def write_csv(path, rows):
    if not rows:
        return
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


class Campaign:
    """Measured runs grouped by (backend, mode, format, size)."""

    def __init__(self, rows):
        self.groups = defaultdict(list)
        for row in rows:
            self.groups[(row["backend"], row["mode"], row["format"], row["size"])].append(row)
        nodes = {r["size"]: int(r["nodes"]) for r in rows}
        self.sizes = sorted(nodes, key=nodes.get)
        self.nodes = nodes
        self.io_sync = rows[0]["io_sync"]

    def rows(self, backend, mode, fmt, size):
        if mode == "none":
            return [r for (b, m, _, s), g in self.groups.items()
                    if b == backend and m == "none" and s == size for r in g]
        return self.groups.get((backend, mode, fmt, size), [])

    def median(self, backend, mode, fmt, size, extract):
        rows = self.rows(backend, mode, fmt, size)
        return statistics.median(extract(r) for r in rows) if rows else None

    def has(self, backend, fmt):
        return all(self.rows(backend, "combined", fmt, s) for s in self.sizes)


def steps_figure(c, out):
    panels = [(b, bl, fm, fl) for b, bl in BACKENDS for fm, fl in FORMATS if c.has(b, fm)]
    if not panels:
        return
    blocks, plots, table = [], [], []
    for i, (b, bl, fm, fl) in enumerate(panels):
        lines = []
        for s in c.sizes:
            values = [c.median(b, "combined", fm, s, extract) for _, extract in STEPS]
            render = c.median(b, "combined", fm, s, RENDER)
            lines.append(f"{s} " + " ".join(f"{v:.9g}" for v in values))
            table.append(dict(backend=b, format=fm, size=s, nodes=c.nodes[s],
                              **{label: v for (label, _), v in zip(STEPS, values)},
                              rendu_png=render, total_sans_rendu=sum(values)))
        blocks.append(f"$steps{i} << EOD\n" + "\n".join(lines) + "\nEOD")
        curves = ", ".join(
            f'$steps{i} using {k + 2}{":xtic(1)" if k == 0 else ""} '
            + (f"title {q(label)} " if i == 0 else "notitle ")
            + f'lc rgb "{COLORS[k]}"' for k, (label, _) in enumerate(STEPS))
        plots.append(f"set title {q(f'{bl} - {fl}')}\nplot {curves}")
    rows, cols = (2, 2) if len(panels) > 2 else (1, len(panels))
    body = f'''set multiplot layout {rows},{cols} title {q(f"Temps de chaque etape du workflow ad-hoc (mediane, {c.io_sync}) - rendu PNG exclu, voir le CSV")}
set style data histograms
set style histogram rowstacked
set style fill solid 0.9 border -1
set boxwidth 0.6
set grid ytics
set yrange [0:*]
set ylabel "Temps (s)"
set xlabel "Configuration"
set key top left font ",10"
''' + "\n".join(plots)
    gnuplot(out / "workflow_steps.png", blocks, body, size="1600,1100")
    write_csv(out / "workflow_steps.csv", table)


def line_panel(name, title, ylabel, series, xs, ticks, log_y=False):
    """series: list of (label, values); returns (blocks, plot command)."""
    blocks, curves = [], []
    for j, (label, values) in enumerate(series):
        block = f"${name}{j}"
        blocks.append(f"{block} << EOD\n" + "\n".join(
            f"{x} {v:.9g}" for x, v in zip(xs, values) if v is not None) + "\nEOD")
        curves.append(f'{block} using 1:2 with linespoints lw 2.5 pt {7 + 2 * j} ps 1.2 '
                      f'lc rgb "{COLORS[j % len(COLORS)]}" title {q(label)}')
    xt = ", ".join(f"{q(t)} {x}" for t, x in zip(ticks, xs))
    cmd = (f"set title {q(title)}\nset ylabel {q(ylabel)}\nset xtics ({xt})\n"
           f"set xrange [{xs[0] - 0.3}:{xs[-1] + 0.3}]\n"
           + ("set logscale y\n" if log_y else "unset logscale y\nset yrange [0:*]\n")
           + "plot " + ", ".join(curves))
    return blocks, cmd


def io_share_figure(c, out):
    xs = list(range(1, len(c.sizes) + 1))
    share, overhead, table = [], [], []
    for b, bl in BACKENDS:
        for fm, fl in FORMATS:
            if not c.has(b, fm):
                continue
            s_vals, o_vals = [], []
            for s in c.sizes:
                io = c.median(b, "combined", fm, s, lambda r: write_time(r) + read_time(r))
                comp = c.median(b, "combined", fm, s, lambda r: f(r, "compute_s"))
                tot = c.median(b, "combined", fm, s, lambda r: f(r, "total_s"))
                ref = c.median(b, "none", fm, s, lambda r: f(r, "total_s"))
                s_vals.append(100 * io / (io + comp))
                o_vals.append(tot - ref)
                table.append(dict(backend=b, format=fm, size=s, nodes=c.nodes[s], io_s=io,
                                  compute_s=comp, part_es_pct=s_vals[-1],
                                  total_s=tot, total_sans_sortie_s=ref, surcout_s=o_vals[-1],
                                  surcout_pct=100 * (tot / ref - 1) if ref else None))
            share.append((f"{bl} {fl}", s_vals))
            overhead.append((f"{bl} {fl}", o_vals))
    if not share:
        return
    b1, p1 = line_panel("share", "Part des E/S : (ecriture + lecture) / (calcul + ecriture + lecture)",
                        "Part des E/S (%)", share, xs, c.sizes)
    b2, p2 = line_panel("over", "Temps ajoute par les sorties : simulation avec sorties - sans sorties",
                        "Surcout du temps total (s)", overhead, xs, c.sizes)
    body = (f"set multiplot layout 1,2 title {q(f'Poids des E/S selon la taille (mediane, {c.io_sync})')}\n"
            "set grid xtics ytics\nset xlabel \"Configuration\"\nset key top left font \",10\"\n"
            + p1 + "\n" + p2)
    gnuplot(out / "io_share.png", b1 + b2, body, size="1700,800")
    write_csv(out / "io_share.csv", table)


def fit(xs, ys):
    mx, my = statistics.mean(xs), statistics.mean(ys)
    a = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sum((x - mx) ** 2 for x in xs)
    return a, my - a * mx


def human(nbytes):
    for unit in ("o", "Kio", "Mio", "Gio", "Tio", "Pio"):
        if abs(nbytes) < 1024:
            return f"{nbytes:.3g} {unit}"
        nbytes /= 1024
    return f"{nbytes:.3g} Eio"


def volume_figure(c, out):
    backend = next((b for b, _ in BACKENDS if any(c.has(b, fm) for fm, _ in FORMATS)), None)
    if backend is None:
        return
    count = int(c.median(backend, "combined", "bin" if c.has(backend, "bin") else "csv", c.sizes[0],
                         lambda r: f(r, "snapshot_count")))
    blocks, curves, labels, table = [], [], [], []
    for j, (fm, fl) in enumerate(FORMATS):
        if not c.has(backend, fm):
            continue
        xs = [c.nodes[s] for s in c.sizes]
        total = [c.median(backend, "combined", fm, s, lambda r: f(r, "raw_output_bytes")) for s in c.sizes]
        snap = [c.median(backend, "combined", fm, s,
                         lambda r: f(r, "snapshot_bytes") / max(f(r, "snapshot_count"), 1)) for s in c.sizes]
        a, b0 = fit(xs, total)
        sa, sb = fit(xs, snap)
        target, target_snap = a * TARGET_NODES + b0, sa * TARGET_NODES + sb
        for s, x, v, vs in zip(c.sizes, xs, total, snap):
            table.append(dict(format=fm, size=s, nodes=x, octets_total=v, octets_par_snapshot=vs))
        table.append(dict(format=fm, size="extrapolation", nodes=int(TARGET_NODES),
                          octets_total=target, octets_par_snapshot=target_snap))
        blocks.append(f"$vol{j} << EOD\n" + "\n".join(f"{x} {v:.9g}" for x, v in zip(xs, total)) + "\nEOD")
        color = COLORS[j]
        curves.append(f'$vol{j} using 1:2 with points pt {7 + 2 * j} ps 2 lc rgb "{color}" '
                      f'title {q(f"{fl} : mesures (S, M, L)")}')
        curves.append(f'({a:.9g}*x + {b0:.9g}) with lines dt 2 lw 2 lc rgb "{color}" '
                      f'title {q(f"{fl} : {sa:.3g} o par noeud et par snapshot ; 19e9 noeuds -> {human(target_snap)} par snapshot, {human(target)} pour {count} snapshots")}')
        labels.append(f'set label {len(labels) + 1} {q(human(target))} at {TARGET_NODES:.6g},{target:.6g} '
                      f'offset -8,{1 - 2 * j} textcolor rgb "{color}"')
        labels.append(f'set arrow from {TARGET_NODES:.6g},graph 0 to {TARGET_NODES:.6g},graph 1 nohead dt 3 lc rgb "#777777"')
    body = f'''set title {q(f"Volume ecrit (snapshots + sismogrammes, {count} snapshots par execution) - extrapolation lineaire")}
set logscale xy
set format x "%.0e"
set xrange [{min(c.nodes.values()) / 2:.6g}:{TARGET_NODES * 5:.6g}]
set xlabel "Nombre de noeuds"
set ylabel "Volume ecrit par execution (octets)"
set grid xtics ytics mxtics mytics
set key top left font ",11"
{chr(10).join(labels)}
plot {", ".join(curves)}'''
    gnuplot(out / "volume_extrapolation.png", blocks, body)
    write_csv(out / "volume_extrapolation.csv", table)


def sync_figure(c, other, out):
    camps = {c.io_sync: c, other.io_sync: other}
    if set(camps) != {"buffered", "fsync"}:
        raise ValueError("La comparaison demande une campagne buffered et une campagne fsync")
    xs = list(range(1, len(c.sizes) + 1))
    blocks, panels, table = [], [], []
    for i, (b, bl) in enumerate(BACKENDS):
        series = []
        for fm, fl in FORMATS:
            if not (camps["buffered"].has(b, fm) and camps["fsync"].has(b, fm)):
                continue
            for sync in ("buffered", "fsync"):
                vals = [camps[sync].median(b, "combined", fm, s, write_time) for s in c.sizes]
                series.append((f"{fl} {sync}", vals))
                for s, v in zip(c.sizes, vals):
                    fs = camps[sync].median(b, "combined", fm, s, lambda r: f(r, "fsync_s"))
                    table.append(dict(backend=b, format=fm, io_sync=sync, size=s,
                                      ecriture_s=v, dont_fsync_s=fs))
        if series:
            bl_, cmd = line_panel(f"sync{i}", f"{bl} : ecriture des snapshots et sismogrammes",
                                  "Temps d'ecriture (s)", series, xs, c.sizes, log_y=True)
            blocks += bl_
            panels.append(cmd)
    if not panels:
        return
    body = (f"set multiplot layout 1,{len(panels)} title {q('Ecriture sans et avec fsync (mediane)')}\n"
            "set grid xtics ytics\nset xlabel \"Configuration\"\nset key top left font \",10\"\n"
            + "\n".join(panels))
    gnuplot(out / "buffered_vs_fsync.png", blocks, body, size=f"{850 * len(panels)},800")
    write_csv(out / "buffered_vs_fsync.csv", table)


def same_campaign(a, b):
    keys = ("machine", "config_hash", "source_hash", "visualize")
    return all({r[k] for r in a} == {r[k] for r in b} for k in keys)


def plot_all(rows, out, sync_rows=None):
    out = Path(out)
    c = Campaign(rows)
    steps_figure(c, out)
    io_share_figure(c, out)
    volume_figure(c, out)
    if sync_rows:
        if not same_campaign(rows, sync_rows):
            raise ValueError("Les campagnes buffered et fsync doivent avoir la meme machine, configuration et code")
        sync_figure(c, Campaign(sync_rows), out)

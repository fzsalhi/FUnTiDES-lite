#!/usr/bin/env python3
"""Environnement de mesure (annexe "Methodologie de mesure", sections 4, 7 et 8).

Enregistre dans un env.json, a cote des resultats :
  machine (CPU, coeurs, memoire), GPU (nvidia-smi, ou "aucun"), systeme de
  fichiers du dossier d'ecriture (df -T), version du code (hash de commit,
  modifications non commitees), options de compilation (CMakeCache.txt du
  build de l'executable), variables OpenMP, et une note libre (nature des
  temps, nombre de repetitions...).

Utilisable comme module (collect / write) ou en ligne de commande :
  python3 tp3/benchmarks/env_info.py --exe build-openmp/bin/semproxy \
      --out quant_S/env.json --note "precision : resultats deterministes, 1 execution"
"""
import argparse
import json
import os
import platform
import subprocess
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

CMAKE_KEYS = ("CMAKE_BUILD_TYPE", "CMAKE_CXX_COMPILER", "CMAKE_CXX_FLAGS_RELEASE", "USE_KOKKOS",
              "ENABLE_CUDA", "COMPILE_FD", "Kokkos_ENABLE_OPENMP", "Kokkos_ENABLE_SERIAL",
              "Kokkos_ENABLE_CUDA", "Kokkos_ENABLE_CUDA_UVM")


def _run(cmd, cwd=None):
    try:
        return subprocess.run(cmd, capture_output=True, text=True, cwd=cwd, timeout=20).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return ""


def _cpu():
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or platform.machine()


def _mem_gib():
    try:
        for line in Path("/proc/meminfo").read_text().splitlines():
            if line.startswith("MemTotal"):
                return round(int(line.split()[1]) / 2**20, 1)
    except OSError:
        pass
    return None


def _gpu():
    out = _run(["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"])
    return [dict(zip(("name", "memory_total", "driver"), map(str.strip, l.split(","))))
            for l in out.splitlines() if l.strip()] or "aucun"


def _filesystem(path):
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    lines = _run(["df", "-T", str(path)]).splitlines()
    if len(lines) < 2:
        return {}
    f = lines[1].split()
    return {"device": f[0], "type": f[1], "mount": f[-1], "dir": str(path.resolve())}


def _cmake(exe):
    """Options du build qui a produit l'executable (cherche CMakeCache.txt au-dessus)."""
    for d in Path(exe).resolve().parents:
        cache = d / "CMakeCache.txt"
        if cache.exists():
            opts = {}
            for line in cache.read_text(errors="replace").splitlines():
                if ":" in line and "=" in line and not line.startswith(("//", "#")):
                    key = line.split(":", 1)[0]
                    if key in CMAKE_KEYS or key.startswith("Kokkos_ARCH_"):
                        val = line.split("=", 1)[1]
                        if not (key.startswith("Kokkos_ARCH_") and val in ("OFF", "")):
                            opts[key] = val
            return {"cmake_cache": str(cache), **opts}
    return {}


def collect(exe, out_dir, note=""):
    commit = _run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT)
    dirty = bool(_run(["git", "status", "--porcelain", "--untracked-files=no"], cwd=ROOT))
    return {
        "date": datetime.now().isoformat(timespec="seconds"),
        "host": platform.node(),
        "os": f"{platform.system()} {platform.release()}",
        "cpu": _cpu(),
        "cpu_count": os.cpu_count(),
        "memory_gib": _mem_gib(),
        "gpu": _gpu(),
        "filesystem": _filesystem(out_dir),
        "commit": commit + ("-dirty" if dirty else ""),
        "branch": _run(["git", "rev-parse", "--abbrev-ref", "HEAD"], cwd=ROOT),
        "executable": str(Path(exe).resolve()) if exe else None,
        "build": _cmake(exe) if exe else {},
        "compiler": _run(["c++", "--version"]).splitlines()[0] if _run(["c++", "--version"]) else "",
        "omp": {k: os.environ[k] for k in ("OMP_NUM_THREADS", "OMP_PROC_BIND", "OMP_PLACES") if k in os.environ},
        "note": note,
    }


def write(path, exe, note="", **extra):
    path = Path(path)
    info = collect(exe, path.parent, note)
    info.update(extra)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(info, indent=2, ensure_ascii=False) + "\n")
    return info


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--exe", default=str(ROOT / "build-openmp/bin/semproxy"))
    ap.add_argument("--out", required=True, help="fichier env.json a ecrire")
    ap.add_argument("--note", default="")
    ap.add_argument("--set", nargs="*", default=[], metavar="CLE=VALEUR",
                    help="informations en plus (configuration, parametres...)")
    a = ap.parse_args()
    extra = dict(kv.split("=", 1) for kv in a.set)
    info = write(a.out, a.exe, a.note, config=extra) if extra else write(a.out, a.exe, a.note)
    print(f"{a.out} : {info['cpu']} | GPU {info['gpu'] if isinstance(info['gpu'], str) else info['gpu'][0]['name']}"
          f" | {info['filesystem'].get('type')} | commit {info['commit']}")


if __name__ == "__main__":
    main()

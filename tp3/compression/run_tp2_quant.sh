#!/usr/bin/env bash
# Relance les analyses du TP2 sur les snapshots reconstruits apres
# quantification, pour plusieurs nombres de bits, et compare a la reference.
#
# Usage (depuis la racine du depot) :
#   bash tp3/compression/run_tp2_quant.sh
#   SEMPROXY=build/bin/semproxy OUT=quant_S MODES="f16 int4 int8" bash tp3/compression/run_tp2_quant.sh
#   BOUNDS=global AMAX=0.3 bash tp3/compression/run_tp2_quant.sh   # bornes globales
#
# Variables (valeurs par defaut entre crochets) :
#   SEMPROXY  executable                               [build-openmp/bin/semproxy]
#   OUT       dossier de sortie                        [quant_runs]
#   MODES     modes de --insitu-compress               [f16 int4 int6 int8 int10 int12 int16]
#   MESH      options de maillage / duree              [S : 20^3 elements, 0.5 s]
#   INTERVAL  pas entre deux snapshots                 [50]
#   BOUNDS    snapshot | global                        [snapshot]
#   AMAX      max|p| fixe, obligatoire si BOUNDS=global
#   SKIP_SIM  1 = ne relance pas les simulations, seulement les analyses
#
# Resultat : $OUT/results_ref, $OUT/results_<mode>, puis le tableau de
# compare_quant.py affiche et sauve dans $OUT/comparaison.txt
set -euo pipefail

ROOT=$(cd "$(dirname "$0")/../.." && pwd)
SEMPROXY=${SEMPROXY:-$ROOT/build-openmp/bin/semproxy}
OUT=${OUT:-quant_runs}
MODES=${MODES:-"f16 int4 int6 int8 int10 int12 int16"}
MESH=${MESH:-"--ex 20 --ey 20 --ez 20 --timemax 0.5 --auto-dt"}
INTERVAL=${INTERVAL:-50}
BOUNDS=${BOUNDS:-snapshot}
AMAX=${AMAX:-}
SKIP_SIM=${SKIP_SIM:-0}

ANALYSE="$ROOT/tp2/benchmarks/archives/analyze_snapshots.py"
ANALYSE_CPM="$ROOT/tp3/compression/analyse_snapshots_cpm.py"
COMPARE="$ROOT/tp3/compression/compare_quant.py"

# Bornes globales : suffixe "+global=<amax>" du mode de compression.
# Ne concerne que les modes intN : f16 garde son propre format.
if [[ $BOUNDS == global ]]; then
  [[ -n $AMAX ]] || { echo "BOUNDS=global demande AMAX=<max|p|>" >&2; exit 1; }
fi
mode_opt() {
  if [[ $BOUNDS == global && $1 == int* ]]; then echo "$1+global=$AMAX"; else echo "$1"; fi
}

mkdir -p "$OUT"

# ---- 1. Simulations : une par mode. Chaque run ecrit les snapshots CSV
#         originaux (snapshot_it_*.csv) ET les .cpm (compressed/*.cpm).
if [[ $SKIP_SIM != 1 ]]; then
  [[ -x $SEMPROXY ]] || { echo "executable introuvable : $SEMPROXY" >&2; exit 1; }
  for m in $MODES; do
    run="$OUT/run_$m"
    rm -rf "$run"; mkdir -p "$run"
    echo ">>> simulation $m"
    # shellcheck disable=SC2086
    "$SEMPROXY" $MESH --is-snapshots --snap-time-interval "$INTERVAL" \
      --snap-folder "$run" --insitu-compress "$(mode_opt "$m")" \
      > "$run/semproxy.log" 2>&1 || { echo "echec, voir $run/semproxy.log" >&2; exit 1; }
  done
fi

first=$(echo "$MODES" | awk '{print $1}')
DT=$(grep -oE 'Time step is [0-9.eE+-]+' "$OUT/run_$first/semproxy.log" | awk '{print $4}')
[[ -n $DT ]] || { echo "dt introuvable dans $OUT/run_$first/semproxy.log" >&2; exit 1; }
echo "dt = $DT"

# ---- Environnement et configuration (annexe de mesure, sections 7 et 8).
# Ce script produit des resultats de PRECISION : ils sont deterministes (meme
# entree -> memes octets), une execution par mode suffit. Les temps affiches
# par semproxy dans run_*/semproxy.log ne sont pas des mesures de performance
# (1 seule execution, sans fsync) : utiliser tp3/benchmarks/bench_p2_timings.py.
# nombre de pas = nombre d'echantillons d'un sismogramme ("leading_zero_samples=a/N")
STEPS=$(grep -oE 'leading_zero_samples=[0-9]+/[0-9]+' "$OUT/run_$first/semproxy.log" | head -1 | cut -d/ -f2)
python3 "$ROOT/tp3/benchmarks/env_info.py" --exe "$SEMPROXY" --out "$OUT/env.json" \
  --note "precision (deterministe) : 1 execution par mode ; aucun temps a exploiter" \
  --set "mesh=$MESH" "snap_interval=$INTERVAL" "modes=$MODES" "bounds=$BOUNDS" "amax=$AMAX" \
        "dt_s=$DT" "steps=${STEPS:-?}" || echo "(env.json non ecrit)" >&2

# ---- 2. Reference : analyse TP2 sur les CSV originaux (identiques d'un run
#         a l'autre, la quantification ne modifie pas la simulation).
echo ">>> analyse reference"
python3 "$ANALYSE" --snap-dir "$OUT/run_$first" --pattern "snapshot_it_*.csv" \
  --dt "$DT" --tag ref --out "$OUT/results_ref"

# ---- 3. Meme analyse sur les snapshots reconstruits (.cpm -> float)
runs=()
for m in $MODES; do
  echo ">>> analyse $m"
  python3 "$ANALYSE_CPM" --cpm-dir "$OUT/run_$m/compressed" \
    --orig-dir "$OUT/run_$m" --orig-pattern "snapshot_it_*.csv" \
    --dt "$DT" --tag "$m" --out "$OUT/results_$m"
  runs+=("$OUT/results_$m")
done

# ---- 4. Comparaison
echo
python3 "$COMPARE" --ref "$OUT/results_ref" --runs "${runs[@]}" | tee "$OUT/comparaison.txt"

# Erreurs de quantification mesurees in-situ (RMSE, erreur max) par mode
echo
echo "mode,rmse_norm_moyen,max_abs_norm_max" | tee "$OUT/erreurs.csv"
for m in $MODES; do
  f="$OUT/run_$m/compress_stats.csv"
  [[ -f $f ]] || continue
  python3 - "$f" "$m" <<'EOF' | tee -a "$OUT/erreurs.csv"
import sys, pandas as pd
d = pd.read_csv(sys.argv[1])
print(f"{sys.argv[2]},{d['rmse_norm'].mean():.3e},{d['max_abs_norm'].max():.3e}")
EOF
done

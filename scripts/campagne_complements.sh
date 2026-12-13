#!/usr/bin/env bash
# Campagne complementaire sur jessica (GPU), apres recompilation :
#   1. cout de l'instrumentation : avec et sans les sondes de chaque pas ;
#   2. cout d'ecriture d'un fichier sur NFS selon sa taille et la sequence d'appels ;
#   3. scalabilite au-dela de L : 40, 80 et 120 elements par axe, GPU seulement.
# Les resultats sont ecrits dans tp3/results/sondes, tp1/benchmarks/results/ecriture
# et tp2/benchmarks/results/tp2_xl_gpu.csv.
set -euo pipefail
cd "$(dirname "$0")/.."

cmake --build build-openmp -j 8 --target semproxy
cmake --build build-cuda -j 8 --target semproxy

python3 tp3/benchmarks/bench_sondes.py \
    --exe build-openmp/bin/semproxy --exe build-cuda/bin/semproxy \
    --sizes 10,15,20 --runs 5 --warmups 1 --out tp3/results/sondes

python3 tp1/benchmarks/bench_ecriture.py --runs 5 --warmups 1 \
    --out tp1/benchmarks/results/ecriture

python3 tp2/benchmarks/run_tp2_benchmarks.py --config tp2/benchmarks/tp2_xl_config.json \
    --exe build-cuda/bin/semproxy --expect-backend gpu \
    --modes baseline,scaling_cfl,snapshot_insitu_gpu,snapshot_insitu_all \
    --runs 5 --warmups 1 --no-plots --output tp2/benchmarks/results/tp2_xl_gpu.csv

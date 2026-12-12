# TP3, personne 2 : protocole de mesure

Ce document applique l'annexe « Méthodologie de mesure » à la quantification (partie 2a) et aux sorties pilotées (partie 3, piste 2). Pour chaque résultat, il indique sur quelle machine il a été obtenu, avec quelle configuration et quel type de temps, et comment le régénérer.

## 1. Deux natures de résultats

| Nature | Exemples | Dépend de la machine ? | Protocole |
|---|---|---|---|
| **Précision / décisions** | erreur de quantification, conclusions TP2 selon le nombre de bits, bornes globales, nombre de snapshots et octets des sorties pilotées, pas d'arrêt | non : à part les derniers chiffres des valeurs, qui dépendent de l'ordre des additions parallèles, le résultat est le même d'une exécution à l'autre | 1 exécution suffit ; `bench_driven.py --repeat n` vérifie que les décisions sont identiques entre répétitions |
| **Temps** | coût de la quantification CPU / GPU, octets lus par l'hôte, coût des indicateurs pilotés, écriture et fsync | oui | au moins 6 exécutions par configuration, la 1re écartée, médiane + min/max, en `buffered` **et** en `fsync`, sur la machine GPU (§7 de l'annexe) |

Les temps affichés dans les logs des runs de précision (`run_tp2_quant.sh`, `bench_driven.py` sans `--repeat`) ne sont **pas** des mesures de performance : une seule exécution, sur portable, sans fsync.

## 2. Machines

| | Portable (résultats de précision) | `hayt` (campagne de temps) |
|---|---|---|
| CPU | Intel Core i5-6200U, 2 cœurs / 4 threads | *à relever : `env.json`* |
| Mémoire | 7,6 Gio | *à relever* |
| GPU | aucun → build CPU, backend Kokkos **OpenMP**, 4 threads | NVIDIA RTX 4000 Ada (*à confirmer : `nvidia-smi`*) |
| Système de fichiers | ext4, disque local (`/dev/sda3`) | *à relever : `df -T`* |
| Compilation | Release, `-O3 -march=native`, gcc 13.3, `USE_KOKKOS=ON`, `ENABLE_CUDA=OFF` | Release, CUDA, `nvcc_wrapper` `sm_89` (README_TP2 §3.2) |

Chaque dossier de résultats contient un `env.json` (écrit par `tp3/benchmarks/env_info.py`) : machine, GPU, système de fichiers, **hash de commit**, options CMake, variables OpenMP, nature des temps.

**Sur CPU, les transferts GPU ↔ hôte n'existent pas** : les données sont déjà en mémoire hôte. Sur GPU, la quantification CPU fait migrer tout le champ (4 octets/nœud) vers l'hôte, alors que `+gpu` ne rapatrie que le résultat (1 ou 2 octets/nœud), et les indicateurs pilotés ne rapatrient que 2 nombres. Ce sont ces écarts que la campagne `hayt` doit chiffrer.

## 3. Configurations (§7 de l'annexe)

Domaine 2000 m × 2000 m × 2000 m, ordre 2, `--auto-dt`. Tailles du groupe : 20 / 40 / 50 éléments par direction (`SIZES` de `bench_tp3_compress.py`).

| Nom | Éléments | Nœuds | dt (s) | Pas (quantification, 0,5 s) | Intervalle snapshots | Snapshots CSV (volume, 1 run) | Mémoire GPU |
|---|---|---|---|---|---|---|---|
| S | 20³ | 68 921 | 0,00963 | 52 | 5 | 11 (18,6 Mo) | *à relever* |
| M | 40³ | 531 441 | 0,00482 | 104 | 10 | 11 (139 Mo) | *à relever* |
| L | 50³ | 1 030 301 | 0,00385 | 130 | 13 | 10 (232 Mo) | *à relever* |

Sorties pilotées : mêmes maillages, mais **3 s** et des **bords absorbants de 400 m** (S : 311 pas, intervalle 10 ; M : 623 pas, intervalle 20). Volume de la sortie régulière en M : 32 snapshots, 461 Mo.

**Écarts aux configurations des TP précédents, et pourquoi :**
- *Quantification* : un snapshot environ toutes les 0,05 s de temps physique (5 / 10 / 13 pas), pour que la régression de la vitesse du front ait au moins 3 points avant que le front atteigne 0,8 × le rayon du domaine. Avec un snapshot tous les 50 pas, il n'y en avait que 2, et la vitesse était indéfinie.
- *Sorties pilotées* : il faut que l'onde puisse quitter la zone d'intérêt. Sans bords absorbants, les réflexions maintiennent l'amplitude et l'arrêt anticipé n'a pas de sens. 3 s laissent le temps à l'onde d'arriver dans le coin (≈ 0,6 s) puis de s'atténuer.
- La L n'a été lancée qu'avec 5 modes en un seul passage (place disque) : les points int4 et int12 viennent d'un premier passage interrompu, avec les mêmes paramètres (même dt, 10 snapshots).

## 4. Résultats, scripts et nature des temps

| Résultat | Script | Données brutes (`tp3/results/p2/`) | Nature |
|---|---|---|---|
| Bits → conclusions TP2 (`bits_vs_conclusions.png`) | `tp3/compression/run_tp2_quant.sh`, puis `tp3/compression/plot_bits.py` | `quant_S`, `quant_M`, `quant_L` | précision, 1 exécution |
| Bornes globales (`bornes.png`) | idem avec `BOUNDS=global AMAX=2.23` | `quant_S_global` | précision, 1 exécution |
| Sorties pilotées : décisions (`driven_decisions.png`, `resume.csv`) | `tp3/driven/bench_driven.py` | `driven_S`, `driven_M` | décisions, vérifiées identiques entre répétitions |
| Sorties pilotées : temps | `tp3/driven/bench_driven.py --repeat 6 --io-sync buffered fsync` | *à produire sur `hayt`* | temps, 5 mesures retenues |
| Quantification CPU / GPU : temps, octets lus par l'hôte | `tp3/benchmarks/bench_p2_timings.py` | *à produire sur `hayt`* | temps, 5 mesures retenues, buffered + fsync |

Ce que mesure `bench_p2_timings.py`, par phase (§6 de l'annexe), à partir du JSON `--metrics-file` de semproxy et de `compress_stats.csv` :
- `compute_s` de la configuration `sans_sortie` comparé à celui de `snapshots` : sur GPU, l'écart montre le **retour des pages UVM** au pas qui suit une sortie (§2) ;
- `quantize_ms` (calcul) et `copy_ms` (transfert vers l'hôte), mesurés séparément, encadrés par des `Kokkos::fence()`. La 1re ligne de chaque run est écartée (premier lancement de kernel) ;
- `host_bytes` : octets lus par l'hôte (÷4 attendu avec `int8+gpu`) ;
- `write_ms` / `fsync_ms` : écriture des `.cpm`, avec fsync si `--io-sync fsync` ;
- `surcout_total_%` par rapport à `sans_sortie` : coût de chaque traitement par rapport à la référence sans traitement.

Le coût de l'instrumentation des sorties pilotées se lit en comparant `sans_traitement` (sortie régulière classique) et `regulier` (mêmes snapshots, avec le calcul des indicateurs) dans `bench_driven.py`.

## 5. Régénérer et versionner

```bash
# précision (portable ou n'importe quelle machine)
OUT=quant_S INTERVAL=5 bash tp3/compression/run_tp2_quant.sh
python3 tp3/compression/plot_bits.py quant_S quant_M quant_L -o bits_vs_conclusions.png
OMP_NUM_THREADS=4 python3 tp3/driven/bench_driven.py --out driven_M --mesh 40 --interval 20

# temps (hayt, build CUDA, machine réservée)
python3 tp3/benchmarks/bench_p2_timings.py --exe build-cuda/bin/semproxy --out tp3/results/p2/timings_gpu
python3 tp3/driven/bench_driven.py --exe build-cuda/bin/semproxy --out tp3/results/p2/driven_M_temps \
    --mesh 40 --interval 20 --repeat 6 --io-sync buffered fsync

# rassembler les données brutes (petits fichiers seulement) et les versionner
python3 tp3/benchmarks/collect_p2_results.py quant_S quant_M quant_L quant_S_global driven_S driven_M \
    --figures bits_vs_conclusions.png bornes.png
git add tp3/results/p2
```

## 6. Limites connues

- Les résultats de précision et de décisions ont été obtenus sur CPU. Ils ne dépendent pas de la machine, aux derniers chiffres près.
- Le hash de commit des résultats produits avant l'ajout d'`env.json` est celui de la collecte (`env.json` marqué « relevé a posteriori »).
- Les lectures des scripts d'analyse ad-hoc (`analyze_snapshots.py`) se font juste après l'écriture : elles sont **à chaud** (servies par le cache). Leurs temps ne sont pas exploités ici.

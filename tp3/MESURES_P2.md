# TP3 : protocole de mesure de la quantification et des sorties pilotées

Ce document applique l'annexe « Méthodologie de mesure » à la quantification (partie 2a) et aux sorties pilotées (partie 3, piste 2). Pour chaque résultat, il indique sur quelle machine il a été obtenu, avec quelle configuration et quel type de temps, et comment le régénérer.

## 1. Deux natures de résultats

| Nature | Exemples | Dépend de la machine ? | Protocole |
|---|---|---|---|
| **Précision / décisions** | erreur de quantification, conclusions TP2 selon le nombre de bits, bornes globales, nombre de snapshots et octets des sorties pilotées, pas d'arrêt | les derniers chiffres peuvent varier avec l'ordre des additions ; une valeur proche d'un seuil peut aussi modifier une décision | 1 exécution suffit ; `bench_driven.py --repeat n` vérifie que les décisions sont identiques entre répétitions |
| **Temps** | coût de la quantification CPU / GPU, octets lus par l'hôte, coût des indicateurs pilotés, écriture et fsync | oui | au moins 6 exécutions par configuration, la 1re écartée, médiane + min/max, en `buffered` **et** en `fsync`, sur jessica (§7 de l'annexe) |

Les temps affichés dans les logs des runs de précision (`run_tp2_quant.sh`, `bench_driven.py` sans `--repeat`) ne sont **pas** des mesures de performance : une seule exécution, sur CPU, sans fsync.

## 2. Machine de référence

Toutes les campagnes du projet (TP1, TP2, TP3) se font sur la même machine, **jessica** :

| | jessica |
|---|---|
| CPU | Intel Core Ultra 9 285 |
| GPU | NVIDIA RTX 4000 Ada, 20 Gio (pilote 615.71.10, CUDA 13.4) |
| Exécutables | `build-openmp` (backend Kokkos OpenMP, `OMP_NUM_THREADS=4`) et `build-cuda` (`nvcc_wrapper`, `sm_89`, cuFFT, `tp2/README.md`), compilés depuis le même commit |
| Système de fichiers | NFS (`unityaccount:/account`, monté sur `/autofs/unityaccount/cremi`), quota de 14 Gio ; toutes les sorties y sont écrites |
| Mémoire, version CUDA | relevées dans l'`env.json` de chaque dossier de résultats |

Sur NFS, le client transmet les données au serveur à la fermeture du fichier (cohérence close-to-open) : le temps `buffered` inclut donc déjà l'essentiel du transfert, et `fsync` n'ajoute que la confirmation du serveur. Les fichiers relus juste après leur écriture restent dans le cache du client : les lectures ad-hoc sont à chaud. Le serveur est partagé avec les autres utilisateurs du CREMI, ce qui contribue à la dispersion des temps d'écriture.

Chaque dossier de résultats contient un `env.json` (écrit par `tp3/benchmarks/env_info.py`) : machine, GPU, système de fichiers (`df -T`), **hash de commit**, options CMake, variables OpenMP, nature des temps.

**Sur CPU, les transferts GPU ↔ hôte n'existent pas** : les données sont déjà en mémoire hôte. Sur GPU, la quantification CPU fait migrer tout le champ (4 octets/nœud) vers l'hôte, alors que `+gpu` ne rapatrie que le résultat (1 ou 2 octets/nœud), et les indicateurs pilotés ne rapatrient que 2 nombres. La campagne GPU mesure ces écarts.

## 3. Configuration de référence (§7 de l'annexe)

Identique du TP1 au TP3 : domaine 2000 m × 2000 m × 2000 m, ordre 2, maillage cartésien, makutu, SEM, **dt = 0,001 s fixe**, **timemax = 1,5 s**, **un snapshot tous les 50 pas**, récepteurs `data/receivers.csv`, slice XY à z = 1000 m.

| Nom | Éléments | Nœuds | Pas | Snapshots |
|---|---|---|---|---|
| S | 10³ | 9 261 | 1 499 | 30 |
| M | 15³ | 29 791 | 1 499 | 30 |
| L | 20³ | 68 921 | 1 499 | 30 |

Protocole des temps : 1 exécution de chauffe écartée + 5 mesures, médiane et min/max, en `buffered` et en `fsync`.

**Écarts à la configuration de référence, et pourquoi :**
- *Sorties pilotées* : des bords absorbants de 400 m sont ajoutés (`--boundaries-size 400`) pour que l'onde puisse quitter le domaine. Dans la configuration de référence (1,5 s), l'arrêt global se déclenche aux trois tailles (pas 496 à S, 494 à M, 408 à L) ; l'arrêt sur la région d'intérêt ne se déclenche pas, car l'onde y reste au-dessus du seuil jusqu'à la fin du calcul. L'étude des décisions d'arrêt sur une simulation plus longue (`--mesh 20 --dt 0 --timemax 3`) se fait à part : c'est un résultat de décisions, pas de temps.
- *Bornes globales* : `AMAX` doit être le max|p| de la simulation de référence de même taille, c'est-à-dire le maximum de |min| et |max| sur tous les snapshots de `quant_S/results_ref/snapshots_stats.csv`.

## 4. Résultats, scripts et nature des temps

| Résultat | Script | Données brutes (`tp3/results/p2/`) | Nature |
|---|---|---|---|
| Bits → conclusions TP2 (`bits_vs_conclusions.png`) | `tp3/compression/run_tp2_quant.sh`, puis `tp3/compression/plot_bits.py` | `quant_S`, `quant_M`, `quant_L` | précision, 1 exécution |
| Bornes globales (`bornes.png`) | idem avec `BOUNDS=global AMAX=…` | `quant_S_global` | précision, 1 exécution |
| Sorties pilotées : décisions d'arrêt | `tp3/driven/bench_driven.py --mesh 20 --dt 0 --timemax 3` | `driven_arret` | décisions, vérifiées identiques entre répétitions |
| Sorties pilotées : temps et volumes | `tp3/driven/bench_driven.py --repeat 6 --io-sync buffered fsync` | `driven_<backend>_<n>` | temps, 5 mesures retenues |
| Quantification CPU / GPU : temps, octets lus par l'hôte | `tp3/benchmarks/bench_p2_timings.py` | `timings_<backend>` | temps, 5 mesures retenues, buffered + fsync |

Ce que mesure `bench_p2_timings.py`, par phase (§6 de l'annexe), à partir du JSON `--metrics-file` de semproxy et de `compress_stats.csv` :
- `compute_s` de la configuration `sans_sortie` comparé à celui de `snapshots` : sur GPU, l'écart montre le **retour des pages UVM** au pas qui suit une sortie (§2) ;
- `quantize_ms` (calcul) et `copy_ms` (transfert vers l'hôte), mesurés séparément, encadrés par des `Kokkos::fence()`. La 1re ligne de chaque run est écartée (premier lancement de kernel) ;
- `host_bytes` : octets lus par l'hôte (÷4 attendu avec `int8+gpu`) ;
- `write_ms` / `fsync_ms` : écriture des `.cpm`, avec fsync si `--io-sync fsync` ;
- `surcout_total_%` par rapport à `sans_sortie` : coût de chaque traitement par rapport à la référence sans traitement.

Le coût de l'instrumentation des sorties pilotées se lit en comparant `sans_traitement` (sortie régulière classique) et `regulier` (mêmes snapshots, avec le calcul des indicateurs) dans `bench_driven.py`.

## 5. Régénérer et versionner

Sur jessica, depuis la racine du dépôt, avec `OMP_NUM_THREADS=4` :

```bash
# précision (CPU)
for t in S:10 M:15 L:20; do
  MESH="--ex ${t#*:} --ey ${t#*:} --ez ${t#*:} --dt 0.001 --timemax 1.5" INTERVAL=50 \
  OUT=quant_${t%:*} bash tp3/compression/run_tp2_quant.sh
done
python3 tp3/compression/plot_bits.py quant_S quant_M quant_L -o bits_vs_conclusions.png

# temps (CPU puis GPU)
for b in openmp cuda; do
  python3 tp3/benchmarks/bench_p2_timings.py --exe build-$b/bin/semproxy --out tp3/results/p2/timings_$b
  for n in 10 15 20; do
    python3 tp3/driven/bench_driven.py --exe build-$b/bin/semproxy --out tp3/results/p2/driven_${b}_$n \
        --mesh $n --repeat 6 --io-sync buffered fsync
  done
done

# décisions d'arrêt anticipé (simulation longue, hors configuration de référence)
python3 tp3/driven/bench_driven.py --out driven_arret --mesh 20 --dt 0 --timemax 3 \
    --interval 10 --max-gap 50 --patience 10 --repeat 2

# rassembler les données brutes (petits fichiers seulement) et les versionner
python3 tp3/benchmarks/collect_p2_results.py quant_S quant_M quant_L quant_S_global driven_arret \
    --figures bits_vs_conclusions.png bornes.png
git add tp3/results/p2
```

## 6. Limites connues

- Les résultats de précision et de décisions sont obtenus sur CPU. Leurs temps ne servent pas à comparer CPU et GPU ; les décisions proches d'un seuil demandent une vérification sur le backend retenu.
- Le hash de commit des résultats produits avant l'ajout d'`env.json` est celui de la collecte (`env.json` marqué « relevé a posteriori »).
- Les lectures des scripts d'analyse ad-hoc (`analyze_snapshots.py`) se font juste après l'écriture : elles sont **à chaud** (servies par le cache). Leurs temps ne sont pas exploités ici.

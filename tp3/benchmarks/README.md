# TP3 — Images PPM et cartes cumulées

Les figures utilisent les campagnes du 12 décembre 2026 sur `jessica` :
Intel Core Ultra 9 285, NVIDIA RTX 4000 Ada Generation, compilation Release.
La simulation utilise CUDA, y compris lorsque les couleurs sont calculées sur CPU.

| Taille | Éléments par axe | Nœuds | Image |
|---|---:|---:|---:|
| S | 10 | 9 261 | 21 × 21 |
| M | 15 | 29 791 | 31 × 31 |
| L | 20 | 68 921 | 41 × 41 |

Ordre 2, domaine de 2 000 m par direction, pas de 0,001 s, 1 499 pas exécutés.
Une image XY tous les 50 pas donne 30 sorties. Une chauffe est écartée, puis
cinq mesures sont conservées. Les points sont les médianes ; les barres donnent
les minimums et maximums. Les étapes sont cumulées sur l'exécution.
Les figures utilisent le temps interne `total_s`, avec initialisation et sorties,
mais sans lancement du processus ni destruction finale de CUDA.

## Figures et résultats

### `ppm_formats.png`

P3 texte et P6 binaire produisent les mêmes pixels. En haut : temps interne et
volume. En bas : encodage et écriture. En L, P6 occupe 152 Ko contre 602 Ko pour
P3, soit environ quatre fois moins. Le temps interne médian vaut 0,287 s en P6
contre 0,312 s en P3 ; les intervalles des mesures se recouvrent.

### `ppm_cpu_gpu.png`

La propagation reste sur GPU. Seul le calcul des images change de processeur.
En haut : temps interne et génération des images. En bas : données utiles lues
par l'hôte et temps de propagation. Les volumes sont logiques, pas un relevé du
trafic réel de la mémoire unifiée.
En L, le temps interne vaut 0,316 s avec couleurs CPU contre 0,287 s avec couleurs
GPU. Les fichiers sont identiques ; ces petites résolutions limitent le gain.

### `normalisation.png`

La palette est bleue pour les pressions négatives, blanche à zéro et rouge pour
les positives. Les bornes sont symétriques. À gauche : borne utilisée pour L,
avec maximum local, borne fixe de 2,5 ou maximum des huit dernières images.
À droite : coût des images pour ces trois méthodes.
La borne fixe permet de comparer les amplitudes entre images ; la méthode locale
rend les petites ondes visibles ; la méthode glissante limite les changements
brusques d'échelle. Les temps restent proches.

### `cartes_cout.png`

Les cartes conservent, en chaque nœud, le maximum de la valeur absolue de la
pression, le premier pas dépassant 0,01 et la somme de p². Elles demandent
16 octets par nœud. En haut : temps interne et mises à jour des cartes.
En bas : mises à jour, copies et sorties ; puis RAM des cartes et volume des
snapshots sur disque. Ce dernier panneau ne donne pas un taux de compression.
En L, le temps interne passe de 0,198 s sans traitement à 0,281 s avec les cartes,
dont 10,8 ms de mises à jour. Leurs accumulateurs occupent 1,1 Mo.

### `cartes_precision.png`

Les cartes calculées à tous les pas sont comparées à celles des 30 snapshots.
En haut : erreurs d'amplitude et arrivées manquées. En bas : retards des arrivées
et erreurs de somme de p². Les erreurs des cartes continues sont divisées par
le maximum de leur référence. Les deux panneaux d'erreurs sont logarithmiques.
En L, l'erreur maximale d'amplitude vaut 11,02 % ; le retard moyen est de 27,8 ms.
Un dépassement bref du seuil peut être manqué et détecté plus tard, d'où des
retards dépassant parfois l'intervalle de 50 ms.

### `ppm_fsync.png`

Deux courbes par panneau : sans et avec `fsync`. En haut : écriture et
synchronisation des images P3, puis P6. En bas : temps interne avec P6, puis
avec les trois cartes. Le CSV de mesures est lui aussi synchronisé.
En L, le temps interne P6 passe de 0,287 à 0,303 s. Le temps cumulé des appels
fsync des 30 images P6 est de 30,7 ms. Ces deux écarts ne s'additionnent pas :
les opérations et la charge du serveur diffèrent entre exécutions. La fermeture
sur NFS contribue déjà au transfert des fichiers, même en mode `buffered`.

## Sources et reproduction

Les données sont dans [tp3_buffered_gpu.csv](results/tp3_buffered_gpu.csv) et
[tp3_fsync_gpu.csv](results/tp3_fsync_gpu.csv). Les JSON décrivent les conditions ;
les fichiers associés `_frames.csv`, `_maps.csv` et `_validation.csv` contiennent
les détails. Les 66 contrôles passent dans chaque campagne, soit 132 contrôles.
Les anciennes mesures de novembre sont conservées séparément.

Les figures existantes se régénèrent depuis la racine du dépôt, sans simulation :

```bash
python3 tp3/benchmarks/plot_tp3_mesures.py \
  --input tp3/benchmarks/results/tp3_buffered_gpu.csv \
  --compare-input tp3/benchmarks/results/tp3_fsync_gpu.csv
```

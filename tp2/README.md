# TP2 — Ad-hoc et in-situ

Comparaison des workflows ad-hoc et in-situ avec les mêmes analyses et les mêmes instants de sortie. Les données brutes sont en binaire float32, comme au TP1. Les mesures sont enregistrées en CSV et JSON.

## Analyses

Les snapshots sont analysés par min, max, moyenne et variance. Les sismogrammes utilisent ces quatre statistiques et une FFT après retrait de la moyenne.

Les statistiques d’un snapshot portent sur tous les nœuds à un instant donné. Celles d’un sismogramme portent sur tous les instants enregistrés par un récepteur. Les valeurs calculées sont enregistrées en CSV ; les figures présentent les temps, les tailles des fichiers et les erreurs.

Le maximum suit l’amplitude de l’onde, la variance sa dispersion et le spectre des sismogrammes leur contenu fréquentiel.

Les statistiques sont mises à jour en flux. La variance utilise Welford en double précision, avec fusion des résultats pour la réduction parallèle. Pour les récepteurs, la mémoire des statistiques ne dépend pas du nombre de pas. La FFT complète conserve toutes les traces en mémoire : son coût mémoire augmente avec le nombre de récepteurs et de pas.

Un histogramme en flux demanderait des classes fixées à l’avance. Les quantiles exacts nécessiteraient de conserver les valeurs ; une mémoire limitée imposerait une approximation. Ces analyses exploratoires restent dans les archives et ne sont pas incluses dans la comparaison.

## Configurations

Les configurations du TP1 sont conservées sur le même serveur.

| Taille | Éléments par axe | Ordre | Nœuds |
|---|---:|---:|---:|
| S | 10 | 2 | 9 261 |
| M | 15 | 2 | 29 791 |
| L | 20 | 2 | 68 921 |

Domaine : 2 000 m par direction. Pas de temps : 0,001 s. Durée demandée : 1,5 s. Un snapshot et une analyse spatiale tous les 50 pas. Les récepteurs de `data/receivers.csv` sont échantillonnés à chaque pas.

Le CPU utilise OpenMP avec 4 threads. Le GPU utilise Kokkos CUDA pour la simulation et cuFFT pour les FFT. Le cas `scaling_cfl` ajuste le pas de temps pour étudier la scalabilité ; il est séparé des comparaisons à pas fixe.

| Données | Format |
|---|---|
| Pressions des snapshots 3D et des slices 2D | Binaire float32 `.bin`, avec métadonnées `.json` |
| Coordonnées des nœuds | `coords.bin` |
| Signaux bruts des récepteurs | Binaire float32 `.bin`, avec métadonnées `.json` |
| Min, max, moyenne, variance et spectres FFT | `.csv` |
| Temps et tailles des fichiers | `.csv` et `.json` |
| Positions des récepteurs en entrée | `data/receivers.csv` |
| Figures et images de pression | `.png` |

Les sorties brutes utilisent le binaire. La comparaison binaire/CSV est conservée dans le TP1.

## Lancement sur le serveur

Prérequis : environnement CUDA et configuration `build-cuda` du TP1, Python avec NumPy et Gnuplot. Exécution depuis la racine du dépôt :

```bash
export PATH="/usr/local/cuda-13.4/bin:/usr/local/cuda/bin:$PATH"
export LD_LIBRARY_PATH="/usr/local/cuda-13.4/lib64:/usr/local/cuda/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
command -v nvcc && \
cmake -S . -B build-openmp -DCMAKE_BUILD_TYPE=Release -DUSE_KOKKOS=ON -DUSE_VECTOR=OFF -DENABLE_CUDA=OFF -DKokkos_ENABLE_CUDA=OFF -DCOMPILE_FD=OFF -DSEMPROXY_ENABLE_CUFFT=OFF && \
cmake --build build-openmp --target semproxy -j 4 && \
cmake -S . -B build-cuda -DCMAKE_BUILD_TYPE=Release -DUSE_KOKKOS=ON -DUSE_VECTOR=OFF -DENABLE_CUDA=ON -DCOMPILE_FD=OFF -DSEMPROXY_ENABLE_CUFFT=ON && \
cmake --build build-cuda --target semproxy -j 4 && \
python3 tp2/benchmarks/run_tp2_benchmarks.py --cpu-exe ./build-openmp/bin/semproxy --gpu-exe ./build-cuda/bin/semproxy --fft --threads 4 --runs 5 --warmups 1
```

La commande compile les deux versions puis lance les campagnes CPU et GPU. Chaque cas a une chauffe et cinq mesures. L’ordre est mélangé et la chauffe est exclue des résultats. Le script contrôle le backend réellement utilisé et compare aussi les résultats numériques hors des mesures de temps.

La configuration CUDA conserve le compilateur et l’architecture du build TP1. Les mesures publiées correspondent aux backends OpenMP et CUDA sur le même serveur.

## Comparaison CPU / GPU

La figure `statistiques_cpu_gpu.png` compare trois méthodes de calcul de min, max, moyenne et variance. La propagation utilise CUDA dans les trois cas, avec les mêmes paramètres de simulation.

| Mode | Calcul des statistiques | Données accessibles au CPU |
|---|---|---|
| `gpu` | Réduction sur GPU sur le champ produit par le solveur CUDA | Copie du résumé de statistiques |
| `hostcopy` | Copie explicite du champ dans un tableau CPU, puis calcul CPU séquentiel | Tout le champ de pression ; copie et calcul chronométrés séparément |
| `cpu` | Lecture du tableau partagé par une boucle CPU séquentielle | Tout le champ ; CUDA gère automatiquement les déplacements de mémoire |

Le champ `pnGlobal` est alloué en mémoire unifiée CUDA (UVM) et mis à jour par le solveur à chaque pas. La réduction GPU utilise directement ce champ. Les accès CPU peuvent déclencher des migrations de pages, suivies de migrations vers le GPU lors des pas suivants.

Les quatre panneaux présentent les temps d’analyse, les données échangées et le temps de propagation. La réduction GPU sert de référence commune aux deux comparaisons de temps d’analyse.

| Panneau | Mesure | Comparaison |
|---|---|---|
| Haut gauche | Temps des statistiques et des copies associées | GPU + retour des résultats / copie explicite du champ + statistiques CPU |
| Haut droite | Temps des statistiques, avec les migrations implicites côté CPU | GPU + retour des résultats / lecture CPU en mémoire unifiée |
| Bas gauche | Quantité logique de données renvoyées au CPU | Résumés de statistiques GPU / copies explicites du champ complet |
| Bas droite | Temps de propagation de l’onde sur GPU, hors statistiques et sorties | Statistiques sur GPU / statistiques CPU en mémoire unifiée |

Les temps d’analyse et les quantités de données échangées sont cumulés sur 30 analyses. Le temps de propagation couvre les 1 499 pas. Pour L, les médianes de calcul sont de 2,6 ms pour la réduction GPU et
9,0 ms pour les statistiques après copie explicite, à laquelle s'ajoutent
1,1 ms de copie. La lecture CPU en mémoire unifiée prend environ 22,1 ms.
Le temps de propagation passe alors de 62,8 à 90,1 ms. Ces données correspondent
à la campagne `tp2_buffered_gpu.csv`.

Les volumes correspondent aux quantités logiques échangées ; le trafic PCIe n’est pas profilé. Dans le mode `cpu`, les migrations UVM sont incluses dans le parcours et aucune copie distincte n’est chronométrée (`stats_copy_s=0`). Les migrations vers le GPU peuvent également augmenter le temps de propagation. Les quatre threads OpenMP concernent la simulation CPU de `cpu_vs_gpu.png` ; les analyses sur l’hôte de `statistiques_cpu_gpu.png` sont séquentielles.

Pour les FFT, la comparaison porte sur la lecture du binaire suivie de NumPy et sur cuFFT pendant la simulation. Avec CUDA, le centrage et la FFT restent sur GPU ; seul le spectre est rapatrié pour l’écriture. Les temps du plan, de la préparation, de la FFT, des transferts et de l’écriture sont séparés.

Les deux versions calculent `dt × abs(rfft(signal - moyenne))`, sans doubler les fréquences positives. NumPy utilise la double précision pour la FFT, cuFFT la simple précision. Les temps de calcul dépendent du workflow, de la bibliothèque et de la précision. Le stockage du spectre complet en CSV peut dépasser celui des traces binaires.

## Slices

Les options sont `--slice-interval`, `--slice-plane=XY|XZ|YZ`, `--slice-position` en mètres et `--slice-folder`. Les slices peuvent être écrites avec ou sans snapshots complets.

Le snapshot complet contient le champ de pression 3D à un instant donné. Une slice contient seulement un plan 2D de ce champ. La propagation reste calculée dans tout le domaine dans les deux cas. Pour L, le snapshot contient 68 921 pressions, contre 1 681 pour la slice XY à z = 1 000 m.

Le plan GLL le plus proche de la position demandée est retenu, sans interpolation. La position réelle est conservée dans le JSON. Le rendu utilise les coordonnées physiques des nœuds, une palette divergente et une normalisation locale symétrique autour de zéro.

La visualisation depuis un snapshot comprend la lecture du champ 3D et la sélection du plan en post-traitement. Pour une slice, le plan est extrait pendant la simulation et seules ses valeurs 2D sont relues. Les deux workflows produisent la même image 2D après la simulation.

La sélection initiale, l’extraction, la copie, l’écriture, la lecture et le rendu sont chronométrés. Leur coût total est comparé à celui d’une sortie complète. Une slice économise des données mais empêche de choisir un autre plan après la simulation.

La figure `slices.png` présente les temps et les tailles des fichiers. Le contrôle numérique enregistré dans `_validation.csv` donne un écart nul entre la slice et les mêmes nœuds du champ complet. Les données situées hors du plan ne sont pas conservées. La figure `precision.png` porte sur l’échantillonnage temporel des snapshots.

## Mesures et précision

`workflow_s` comprend la simulation et son post-traitement. Pour les analyses numériques : lecture, calcul et écriture des résultats. Pour `visual_full` et `visual_slice` : la visualisation est également incluse.

Les familles de traitements sont mesurées dans des exécutions distinctes. Le workflow sismogrammes comprend la propagation 3D et l’analyse des récepteurs, sans sortie de snapshots. Le cas FFT ajoute le calcul spectral aux statistiques des récepteurs. Le workflow de visualisation comprend les sorties, la lecture et le rendu du plan choisi.

Les temps de calcul, d’écriture, de lecture, d’analyse et de rendu sont séparés. Les graphiques de stockage comptent les données et les résultats, sans les journaux du benchmark. Le temps total du workflow inclut les étapes détaillées.

Les campagnes `buffered` ferment les fichiers sans synchronisation explicite ; les campagnes `fsync` ajoutent cette synchronisation. Les lectures peuvent profiter du cache système. Le paramètre `io_sync` du fichier de configuration permet de mesurer les écritures de simulation avec `fsync`. Les sorties Python restent buffered. Les figures donnent la médiane et les extrêmes ; le résumé conserve aussi la moyenne et l’écart-type.

La comparaison de temps garde l’intervalle 50 des deux côtés. Pour la précision, une exécution analyse tous les pas ; les intervalles 1, 2, 5, 10, 20, 50 et 100 sont ensuite extraits. Le maximum de pression et la moyenne temporelle des moyennes spatiales sont comparés à la référence complète. L’erreur est divisée par le maximum global de |p|, déduit des min/max. Un pic entre deux sorties peut être manqué par les snapshots. Les sismogrammes voient tous les pas dans les deux méthodes : leur échantillonnage est identique.

Une vérification par taille compare les statistiques et les spectres sur les mêmes données. Les valeurs et coordonnées des slices sont aussi comparées au snapshot complet. Les écarts sont enregistrés dans `_validation.csv` ; un dépassement de tolérance arrête la campagne.

## Résultats et figures

Les données des campagnes de référence du 12 décembre 2026 sont dans `benchmarks/results/` : 180 mesures CPU et 195 mesures GPU, sur le serveur `jessica` (Core Ultra 9 285, RTX 4000 Ada). Chaque cas comporte cinq mesures, après une chauffe exclue des résultats. Les 60 contrôles numériques enregistrés dans les CSV de validation passent, avec des slices identiques au sous-ensemble correspondant du champ complet.

Les figures sont regroupées dans `benchmarks/plots/`, avec deux ou quatre panneaux par image. Dans le tableau ci-dessous, A, B, C et D désignent respectivement les positions haut gauche, haut droite, bas gauche et bas droite ; pour deux panneaux, A et B désignent la gauche et la droite. Les analyses ad-hoc/in-situ utilisent la campagne CUDA. Les deux campagnes interviennent dans les comparaisons CPU/GPU et la scalabilité. Les résultats OpenMP sont conservés dans les CSV et dans `plots/summary.csv`.

| Figure | Panneaux | Contenu et comparaisons |
|---|---:|---|
| `snapshots.png` | 4 | A : workflow des snapshots ; B : taille des fichiers ; C : calcul de min, max, moyenne et variance ; D : décomposition des coûts pour L. Deux méthodes : ad-hoc binaire / in-situ. |
| `sismogrammes.png` | 4 | A : workflow des récepteurs ; B : taille des fichiers ; C : calcul des quatre statistiques temporelles ; D : décomposition des coûts pour L. Deux méthodes : ad-hoc binaire / in-situ, sans FFT. |
| `fft.png` | 4 | A : workflow des récepteurs avec statistiques et FFT ; B : taille des fichiers ; C : calcul spectral NumPy / noyau cuFFT ; D : traitement détaillé pour L, plan et écritures compris. |
| `slices.png` | 4 | A : workflow avec image 2D ; B : fichiers du champ 3D / fichiers du plan 2D ; C : préparation et E/S pour L ; D : rendu de la même image 2D. |
| `statistiques_cpu_gpu.png` | 4 | A : GPU / CPU avec copie explicite ; B : GPU / CPU en mémoire unifiée ; C : données logiques copiées ; D : temps de propagation GPU. |
| `precision.png` | 2 | A : erreur du maximum ; B : erreur de la moyenne temporelle. Une courbe par taille S/M/L, selon l’intervalle entre snapshots. |
| `scalabilite.png` | 4 | A : nombre de pas sous CFL ; B : taille d’un champ de pression ; C : propagation CPU ; D : propagation GPU. Mesure / modèle dans chaque panneau. |
| `cpu_vs_gpu.png` | 2 | A : propagation de l’onde hors sorties ; B : simulation, sauvegarde du snapshot 3D, lecture et image 2D. Une courbe CPU et une courbe GPU. |

Les courbes de temps présentent la médiane et les extrêmes des cinq mesures. Dans les panneaux statistiques, le temps de calcul couvre conjointement min, max, moyenne et variance ; les valeurs de ces quatre statistiques restent dans les fichiers de résultats. Dans `cpu_vs_gpu.png` et les panneaux de propagation sous CFL, le calcul désigne la propagation de l’onde, hors sorties et analyses. Les variantes d’analyse sur l’hôte utilisent une boucle CPU séquentielle ; les quatre threads OpenMP concernent la simulation CPU.

L’axe horizontal représente S/M/L, sauf pour la précision (intervalle entre snapshots) et la scalabilité (nombre d’éléments par direction). Les tailles des snapshots et les quantités transférées sont affichées en échelle logarithmique. Le calcul seul de `cpu_vs_gpu.png` utilise également une échelle logarithmique.

Les barres empilées décomposent les étapes instrumentées pour L, hors calcul et initialisation de la simulation. Le temps complet est présenté dans le même fichier pour S, M et L. Les détails de chaque répétition restent dans les CSV.

Dans `precision.png`, l’erreur du maximum est exprimée en pourcentage de max |p| et l’erreur de la moyenne en unités de 10⁻⁶ de max |p|. Les deux panneaux utilisent la même amplitude de normalisation, avec des échelles verticales adaptées à l’ordre de grandeur des erreurs.

Dans `fft.png`, le temps NumPy inclut le calcul des amplitudes. Le temps du noyau cuFFT couvre la transformation seule ; les amplitudes sont calculées lors de la sortie C++. La comparaison du traitement complet inclut ces différences de répartition des calculs et de précision.

Régénération des figures depuis les CSV de la campagne :

```bash
python3 tp2/benchmarks/run_tp2_benchmarks.py --plot-only tp2/benchmarks/results/tp2_buffered_gpu.csv
```

Le CSV CPU de la même campagne est détecté automatiquement. Sélection explicite des deux sources :

```bash
python3 tp2/benchmarks/plot_tp2_benchmarks.py --compare CHEMIN_cpu.csv CHEMIN_gpu.csv
```

Sélection des figures :

```bash
python3 tp2/benchmarks/run_tp2_benchmarks.py --plot-only tp2/benchmarks/results/tp2_buffered_gpu.csv --figures snapshots,fft,slices
```

La régénération complète supprime les anciens fichiers de tracé répertoriés dans les dossiers `plots/cpu/`, `gpu/` et `cpu_vs_gpu/`. Les mesures CSV/JSON et les archives sont conservées.

`--modes` limite les cas de benchmark ; `--no-plots` conserve seulement les mesures. `--keep-data` garde les sorties brutes ; sinon elles sont supprimées après traitement. Elles sont écrites dans `tp2/data/`, sur le système de fichiers du dépôt. `--quick` utilise de petites tailles de contrôle, différentes de S/M/L.

## Résultats de la campagne

Les figures utilisent `tp2_buffered_cpu.csv` et `tp2_buffered_gpu.csv`, collectés
le 12 décembre 2026. Les campagnes `tp2_fsync_*` conservent les essais avec
synchronisation. Les valeurs suivantes sont les médianes du workflow CUDA :

| Traitement | S ad-hoc (s) | S in situ (s) | M ad-hoc (s) | M in situ (s) | L ad-hoc (s) | L in situ (s) |
|---|---:|---:|---:|---:|---:|---:|
| Statistiques des snapshots | 1,308 | 0,509 | 1,298 | 0,543 | 1,578 | 0,513 |
| Statistiques des sismogrammes | 0,537 | 0,541 | 0,642 | 0,499 | 0,555 | 0,516 |
| Statistiques et FFT | 0,607 | 0,853 | 0,556 | 0,873 | 0,555 | 0,868 |

Pour les snapshots L, le workflow passe de 1,58 à 0,51 s et le volume de 9,1 Mo
à environ 3,4 Ko. Les écritures et relectures évitées comptent davantage que
les quelques millisecondes d'écart entre NumPy et la réduction Kokkos.

Pour les sismogrammes, les traces binaires occupent seulement 24 Ko et les
intervalles des temps se recouvrent pour les statistiques. Le noyau cuFFT prend
environ 21 µs, mais le plan coûte 0,305 s dans cette campagne. Le workflow FFT
in situ atteint ainsi 0,868 s contre 0,555 s en ad-hoc. Ce coût fixe concerne
nos exécutions courtes ; il ne décrit pas le coût d'un plan réutilisé.

La slice L réduit les données de 9,1 à 0,229 Mo. Le workflow passe de 4,22 à
3,55 s : le rendu du même plan 2D reste présent dans les deux cas. À 50 pas
entre snapshots, l'erreur normalisée du maximum vaut environ 1,2 %, 5,8 % et
11,0 % sur S, M et L. Les 27 contrôles CPU et les 33 contrôles GPU passent pour
chaque mode d'E/S, soit 120 contrôles sur les campagnes de référence.

## Scalabilité

À ordre fixe, un champ contient O(N³) valeurs. Sous CFL, le nombre de pas pour une durée physique fixée augmente comme N, donc le calcul total comme N⁴. Une sortie tous les k pas donne un volume total en N⁴ ; une sortie à intervalle physique fixe donne N³. Une slice contient O(N²) valeurs.

Le fichier `_scalability.json` confronte ces lois aux mesures S/M/L et donne l’extrapolation à 19 milliards de nœuds. En float32 : 76 Go par champ, 228 Go de coordonnées une fois, au moins 152 Go pour deux champs de pression. Une slice carrée représente environ 28,5 Mo de pression. Ces tailles dépassent la mémoire du GPU du serveur ; le modèle ne prend pas en compte une distribution sur plusieurs machines.

Les exposants ajustés aux trois tailles sont environ 2,89 pour le volume d’un champ et 1,01 pour le nombre de pas. Le calcul CPU sous CFL donne 3,88, proche de N⁴ ; le calcul GPU donne 1,20. Les petites tailles testées ne montrent donc pas le régime asymptotique N⁴ sur GPU. Le coût des lancements et la faible occupation sont des explications possibles ; l’exposant 1,20 ne doit pas servir à prédire le temps d’un problème de 19 milliards de nœuds.

Le modèle de volume prévoit environ 15,96 To pour une sortie tous les 50 pas sous CFL, contre 2,508 To pour une sortie toutes les 0,05 s physiques, coordonnées comprises une fois. Ces volumes sont des extrapolations du modèle, pas des écritures effectuées sur le serveur.

Dans cette campagne, l’in-situ apporte un gain net pour les snapshots si les statistiques suffisent. L’ad-hoc garde l’avantage de pouvoir changer d’analyse après coup. Pour les sismogrammes, déjà petits, les économies de stockage sont mesurées mais le gain en temps n’est pas systématique. Le coût du traitement en flux, du plan FFT et des sorties doit être pris en compte avant de choisir le workflow.

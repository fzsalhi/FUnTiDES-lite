# TP3 partie 3, piste 2 : sorties pilotées

Au lieu d'écrire un snapshot tous les `k` pas, la simulation décide **elle-même** quand écrire, à partir d'indicateurs calculés in-situ. Tout passe par `--insitu-extra driven`, depuis le point d'appel commun `runInSituProcessing()`.

## Options

| Option | Rôle | Défaut |
|---|---|---|
| `--insitu-extra driven` | active les sorties pilotées (nécessite `--is-snapshots`) | |
| `--driven-roi x0:x1,y0:y1,z0:z1` | **région d'intérêt** : boîte (en m) où l'on mesure les indicateurs, et seuls nœuds écrits dans les snapshots | tout le domaine |
| `--driven-trigger T` | **événement** : on n'écrit que lorsque max\|p\| dans la ROI ≥ T | 0 (désactivé) |
| `--driven-change tol` | **fréquence adaptative** : on écrit dès que max\|p − p_dernier\| ≥ tol dans la ROI | 0 (désactivé) |
| `--snap-time-interval k` | écart maximal entre deux snapshots (avec les autres critères), ou intervalle fixe sinon | 50 |
| `--driven-stop f` | **arrêt anticipé** : une fois l'événement vu, on arrête si max\|p\| dans la ROI < f × pic … | 0 (désactivé) |
| `--driven-patience n` | … pendant `n` vérifications consécutives | 5 |
| `--driven-check c` | indicateurs évalués tous les `c` pas | 1 |
| `--driven-file f.csv` | journal : `step,time_s,roi_max,change,active,written,reason` | |

Sans `trigger`, `change` ni `stop`, la sortie est identique octet pour octet à la sortie régulière.

## Implémentation

- **Un seul `parallel_reduce` Kokkos** par vérification (`DrivenReduction`, `sem_proxy.h`) calcule max\|p\| et max\|p − p_dernier\| sur les nœuds de la ROI. Seuls 2 flottants reviennent à l'hôte, quelle que soit la taille du maillage. Cela fonctionne sur CPU comme sur GPU.
- La ROI est un masque d'octets (1 par nœud), construit une fois. `p_dernier` est une copie du dernier champ écrit : un champ de plus en mémoire, alloué seulement avec `--driven-change`.
- Décision (`SEMproxy::drivenOutputs`, `sem_proxy.cc`) : `active = (pas de seuil) ou roi_max ≥ T`. Si `active`, on écrit au premier pas actif (`event`), si le changement dépasse `tol` (`change`), ou si `k` pas sont passés (`interval`).
- La ROI s'applique aussi aux snapshots écrits, via `snapshotNodes()`. **Limite** : les fichiers compressés `.cpm` de la partie 2 contiennent toujours tout le champ.

## Choix des indicateurs

- **Fréquence adaptative** : un critère relatif en norme L2, ‖p − p_dernier‖ / ‖p‖, ne convient pas. L'énergie Σp² se conserve, donc une onde qui se déplace change d'une fraction constante d'elle-même à chaque pas (environ 0,33 par pas, du début à la fin) et ce critère ne fait pas varier la fréquence. Le critère retenu, max\|p − p_dernier\| ≥ tol, est en unités de pression et donne une garantie : avec `--driven-check 1`, tout champ non écrit diffère du dernier snapshot écrit de moins de `tol` en tout nœud de la ROI.
- **Arrêt anticipé** : il doit porter sur la ROI. Sur tout le domaine, l'amplitude décroît avec la distance à la source (étalement géométrique) : la simulation s'arrête avant que l'onde n'atteigne la zone d'intérêt.

## Mesures

```bash
OMP_NUM_THREADS=4 python3 tp3/driven/bench_driven.py --out driven_S
OMP_NUM_THREADS=4 python3 tp3/driven/bench_driven.py --out driven_M --mesh 40 --interval 20
```
Paramètres par défaut : 3 s, bords absorbants de 400 m, ROI = coin `1500:2000` sur les trois axes (la source est au centre), T = 0,005, tol ∈ {0,05 ; 0,2 ; 0,5}, arrêt à 20 % du pic pendant 10 pas. Le script produit `resume.csv` et `driven_decisions.png` (max\|p\| dans la ROI au cours du temps, avec les snapshots écrits).

Résultats en S (20³, sortie régulière tous les 10 pas, CPU Intel i5-6200U, OpenMP 4 threads, une exécution) :

| scénario | snapshots | octets (% du régulier) | arrêt au pas |
|---|---|---|---|
| régulier | 32 | 100 % | – |
| roi | 32 | 2,1 % | – |
| événement | 25 | 1,7 % | – |
| adaptatif tol = 0,05 | 77 | 234 % | – |
| adaptatif tol = 0,2 | 29 | 87 % | – |
| adaptatif tol = 0,5 | 17 | 51 % | – |
| arrêt ROI | 13 | 0,9 % | 186 / 311 |
| arrêt global (piège) | 5 | 13,5 % | 41 / 311 |
| combiné | 8 | 0,5 % | 186 / 311 |

Le coût des indicateurs est d'environ 0,3 à 1 ms par vérification, soit autour de 1 % du temps de calcul. Ces temps viennent d'une seule exécution sur CPU : les mesures de temps se font avec `--repeat 6` sur la machine GPU (voir `tp3/MESURES_P2.md`).

## À discuter dans le rapport (ce qu'on risque de manquer)

- **Seuil d'événement** : en dessous de T, rien n'est écrit. Le début de l'arrivée (le précurseur de faible amplitude, entre 0,5 et 0,63 s ici) est perdu. T se choisit comme `AMAX` en quantification : à partir d'un run pilote, ou du niveau de bruit.
- **Fréquence adaptative** : les snapshots se concentrent sur la phase forte, près de la source. Les phases faibles (arrivée et réflexions dans la ROI) n'ont presque plus de snapshots. Un `tol` trop petit écrit **plus** que la sortie régulière (tol = 0,05 : 234 %). Le seuil doit être relié à l'amplitude qu'on veut suivre.
- **Arrêt anticipé** : à 20 % du pic, la simulation s'arrête à 1,8 s et rate la réflexion qui remonte vers 2,0 s (≈ 32 % du pic). Sur tout le domaine, elle s'arrête à 0,4 s, avant même l'arrivée de l'onde dans la ROI.
- **ROI** : le gain dépend de la taille de la boîte (ici 2 % des nœuds). Tout ce qui se passe hors de la boîte est perdu définitivement.
- **Vérifier moins souvent** (`--driven-check c` > 1) réduit le coût, mais un événement plus court que `c` pas peut passer entre deux vérifications.

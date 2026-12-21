# Projet Home Credit — Sujet 03 · Groupe 9

**Équipe :** YOUSSOUFOU Malikath Reussite (P1) · HOUNYO Charbel (P2) · AKPOTIN Fresnel (P3)

**Le problème :** pour chaque demande de crédit, décider d'accorder ou de refuser. 8,07 % des dossiers finissent en
défaut.

**La métrique :** le coût moyen par dossier. Accorder un crédit à un client qui fera défaut coûte 10, refuser un bon
client coûte 1. On refuse donc dès que la probabilité de défaut dépasse 1/11 ≈ 0,091.

## Lancer le projet

```bash
pip install -r requirements.txt
python main.py
```

Placer d'abord `train.csv` et `a_decider.csv` dans `data/` ou dans `donnees/` (ces dossiers ne sont pas suivis par
Git), ou indiquer leur dossier dans la variable d'environnement `DONNEES_PROJET`. Le pipeline complet tourne en
**une trentaine de secondes**, sur un processeur ordinaire et sans GPU.

| Commande | Ce qu'elle fait | Ce qu'elle écrit |
|---|---|---|
| `python main.py` | tout : prépare, entraîne, mesure, écrit la soumission | `sorties/soumission.csv` (+ copie à la racine) |
| `python main.py --etape inventaire` | inventaire et contrôle qualité | rien (affiché) |
| `python main.py --etape preparer` | seulement la préparation | `sorties/table_preparee.parquet` |
| `python main.py --etape entrainer` | entraînement et score sur le contrôle | `sorties/modele.pkl`, `sorties/figures/scores_controle.png` |
| `python main.py --etape predire` | prédiction à partir du modèle enregistré | `sorties/soumission.csv` |
| `python main.py --etape essai --nom <nom>` | lance un essai nommé (ou `--nom tous`) | une ligne dans `sorties/essais.csv` |
| `python main.py --graine 7` | change la graine, sans changer de code | — |
| `python main.py --help` | liste les étapes, les options et les essais | — |

## Résultat

Mesuré sur le contrôle : 20 % de `train.csv`, découpage stratifié, graine 42.

| Décision | Coût moyen par dossier |
|---|---|
| **Boosting (modèle retenu)** | **0,532** (barre de bruit 0,007) |
| Régression logistique | 0,539 |
| Forêt aléatoire | 0,556 |
| Arbre seul | 0,752 |
| Plancher : tout accorder | 0,807 |

Le boosting et la logistique sont à une barre de bruit d'écart : ils ne se départagent pas nettement. Le détail est
dans `seance_3.ipynb` (étape 3.11) et `seance_4.ipynb` (étape 4.10).

## Structure

```
main.py              le point d'entrée : il appelle, il ne calcule rien
config.py            chemins, graine, colonnes, coûts, modèle retenu
src/
  donnees.py         charger (cache Parquet), inventorier, contrôler la qualité
  decoupage.py       séparer apprentissage et contrôle (80/20 stratifié)
  preparation.py     LA fonction preparer() : trous, encodage, centrage
  modeles.py         les quatre familles de la séance 3, entraîner, prédire
  mesures.py         coût moyen, seuil de décision, plancher, barre de bruit, verdict
  essais.py          le registre des essais : une fonction par mutation
  rapport.py         soumission.csv, essais.csv, figures
sorties/             tout ce que le code produit
seance_1.ipynb … seance_4.ipynb   les carnets de groupe, exécutés
apkotin-fresnel/, hounyo-charbel/, youssoufou-reussite/   les carnets individuels
```

## Les essais

`sorties/essais.csv` est rempli par `python main.py --etape essai`. Chaque essai part du modèle retenu et n'y change
qu'une seule chose. Son attendu est écrit dans `src/essais.py` avant le lancement.

`sorties/essais_seance_4.csv` contient les essais du carnet de la séance 4, qui ont la forêt comme référence.

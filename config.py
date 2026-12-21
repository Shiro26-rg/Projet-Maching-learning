"""Réglages du projet : chemins, graine, noms de colonnes, coûts. Aucune donnée, aucun modèle."""
import os
from pathlib import Path

RACINE = Path(__file__).resolve().parent


def _dossier_donnees():
    """data/ (structure du cours), sinon donnees/, sinon la variable d'environnement DONNEES_PROJET."""
    pistes = [Path(os.environ["DONNEES_PROJET"])] if os.environ.get("DONNEES_PROJET") else []
    pistes += [RACINE / "data", RACINE / "donnees"]
    for piste in pistes:
        if (piste / "train.csv").is_file():
            return piste
    return pistes[0]


DOSSIER_DONNEES = _dossier_donnees()
CHEMIN_TRAIN = DOSSIER_DONNEES / "train.csv"
CHEMIN_TEST = DOSSIER_DONNEES / "a_decider.csv"        # les demandes à décider (sans TARGET)
DOSSIER_CACHE = RACINE / "_cache_parquet"

SORTIES = RACINE / "sorties"
CHEMIN_SOUMISSION = SORTIES / "soumission.csv"
CHEMIN_SOUMISSION_RACINE = RACINE / "soumission.csv"   # exigé par le carnet de démarrage
CHEMIN_ESSAIS = SORTIES / "essais.csv"
CHEMIN_MODELE = SORTIES / "modele.pkl"
CHEMIN_TABLE_PREPAREE = SORTIES / "table_preparee.parquet"
DOSSIER_FIGURES = SORTIES / "figures"

GRAINE = 42
PART_CONTROLE = 0.20                                   # étape 2.1 : 80/20 stratifié

CIBLE = "TARGET"
IDENTIFIANT = "SK_ID_CURR"
A_ECARTER = [CIBLE, IDENTIFIANT, "FLAG_MOBIL"]          # étape 1.8 : cible, identifiant, constante
CODE_SANS_EMPLOI = 365243                              # DAYS_EMPLOYED : code spécial (étape 1.5)

COUT_DEFAUT_ACCORDE = 10                               # étapes 1.11-1.12
COUT_BON_CLIENT_REFUSE = 1
SEUIL_COUT = COUT_BON_CLIENT_REFUSE / (COUT_BON_CLIENT_REFUSE + COUT_DEFAUT_ACCORDE)

# Modèle retenu à l'étape 4.10 : le boosting, sur la préparation des arbres (3.3 et 3.4).
FAMILLE = "boosting"
PARAMETRES = {}
PREPARATION = {"encodage": "ordinal", "centrer": False, "indicateurs": True}

"""Charger, inventorier, contrôler la qualité (séance 1). Ni préparation, ni modélisation."""
import numpy as np
import pandas as pd
import pyarrow.csv as pvc
import pyarrow.parquet as pq

import config


def charger(chemin):
    """Lit un CSV en passant par un cache Parquet (construit une seule fois)."""
    config.DOSSIER_CACHE.mkdir(exist_ok=True)
    cache = config.DOSSIER_CACHE / (chemin.stem + ".parquet")
    if not cache.is_file() or cache.stat().st_mtime < chemin.stat().st_mtime:
        pq.write_table(pvc.read_csv(str(chemin)), str(cache))
    table = pd.read_parquet(cache)
    # pyarrow lit une case texte vide comme "" : on la remet en valeur manquante.
    texte = table.select_dtypes(exclude="number").columns
    table[texte] = table[texte].replace("", np.nan)
    return table


def inventaire(train, test):
    """Étapes 1.1 à 1.9 en bref : dimensions, cible, types, trous, doublons."""
    print(f"train : {train.shape[0]:,} lignes × {train.shape[1]} colonnes")
    print(f"à décider : {test.shape[0]:,} lignes × {test.shape[1]} colonnes")
    print(f"taux de défaut : {train[config.CIBLE].mean():.2%} "
          f"({int(train[config.CIBLE].sum()):,} défauts sur {len(train):,})")
    print("types :", train.dtypes.astype(str).value_counts().to_dict())
    trous = train.isna().mean().sort_values(ascending=False)
    print(f"colonnes avec des trous : {int((trous > 0).sum())}, dont {int((trous > 0.3).sum())} à plus de 30 %")
    print("les 5 plus trouées :", trous.head(5).round(3).to_dict())
    print("lignes en double (hors identifiant) :",
          int(train.drop(columns=config.IDENTIFIANT).duplicated().sum()))
    print("DAYS_EMPLOYED = 365243 (code spécial) :",
          int((train["DAYS_EMPLOYED"] == config.CODE_SANS_EMPLOI).sum()))
    constantes = [c for c in train.columns if train[c].nunique(dropna=False) == 1]
    print("colonnes constantes :", constantes)


def controler(table):
    """Vérifie les règles de qualité (étapes 1.5 et 1.7) et rend la table à utiliser."""
    if config.CIBLE in table:
        assert set(table[config.CIBLE].unique()) <= {0, 1}, "TARGET doit valoir 0 ou 1"
    assert table[config.IDENTIFIANT].is_unique, "identifiants en double"
    doublons = table.drop(columns=config.IDENTIFIANT).duplicated()
    if doublons.any():                                  # aucun dans nos données (étape 1.7)
        table = table.loc[~doublons]
    return table


def colonnes_variables(table):
    """Étape 1.8 : tout sauf la cible, l'identifiant et la constante FLAG_MOBIL."""
    return [c for c in table.columns if c not in config.A_ECARTER]

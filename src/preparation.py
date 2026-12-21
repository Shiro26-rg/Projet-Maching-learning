"""LA fonction de préparation (étape 3.5), avec les décisions 3.1, 3.3 et 3.4."""
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import KFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler, TargetEncoder

import config


def _encodeur(encodage, graine):
    if encodage == "onehot":
        return OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    if encodage == "ordinal":
        return OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)
    if encodage == "cible":
        return TargetEncoder(cv=KFold(n_splits=5, shuffle=True, random_state=graine))
    raise ValueError(f"encodage inconnu : {encodage}")


def preparer(table, preparateur=None, cible=None, colonnes=None, colonnes_cat=None,
             encodage="ordinal", centrer=False, indicateurs=True, graine=config.GRAINE):
    """Appelée par l'entraînement ET par la prédiction.

    preparateur=None : APPREND la préparation (médianes, modalités, échelles), sur l'apprentissage seul ;
    preparateur donné : APPLIQUE ce qui a été appris, sans rien réajuster.
    Accepte une table brute (étape 3.6) : texte, cases vides, colonnes en trop ou absentes.
    Rend (matrice, preparateur).
    """
    if preparateur is None:
        num = [c for c in colonnes if c not in colonnes_cat]
        cat = [c for c in colonnes if c in colonnes_cat]
    else:
        num, cat = preparateur["num"], preparateur["cat"]

    t = table.reindex(columns=num + cat)
    t[num] = t[num].apply(pd.to_numeric, errors="coerce")
    t[cat] = t[cat].astype(object).where(t[cat].notna() & t[cat].ne(""), np.nan)
    if "DAYS_EMPLOYED" in num:                                  # code spécial → trou (3.1)
        t["DAYS_EMPLOYED"] = t["DAYS_EMPLOYED"].mask(t["DAYS_EMPLOYED"] == config.CODE_SANS_EMPLOI)

    if preparateur is None:
        etapes_num = [("trou", SimpleImputer(strategy="median", add_indicator=indicateurs,
                                             keep_empty_features=True))]
        if centrer:                                             # seulement pour le linéaire (3.4)
            etapes_num.append(("centrer", StandardScaler()))
        transformeur = ColumnTransformer([
            ("num", Pipeline(etapes_num), num),
            ("cat", Pipeline([("trou", SimpleImputer(strategy="constant", fill_value="MANQUANT")),
                              ("encodage", _encodeur(encodage, graine))]), cat),
        ], remainder="drop", sparse_threshold=0)
        matrice = transformeur.fit_transform(t, cible)
        preparateur = {"num": num, "cat": cat, "transformeur": transformeur}
    else:
        matrice = preparateur["transformeur"].transform(t)
    return matrice, preparateur


def ajuster(apprentissage, colonnes, colonnes_cat, graine=config.GRAINE, **options):
    """Apprend la préparation sur l'apprentissage SEUL. Rend (matrice, preparateur)."""
    return preparer(apprentissage, cible=apprentissage[config.CIBLE].to_numpy(), colonnes=colonnes,
                    colonnes_cat=colonnes_cat, graine=graine, **options)


def appliquer(preparateur, table):
    """Applique une préparation déjà apprise, jamais réajustée."""
    return preparer(table, preparateur)[0]


def noms_colonnes(preparateur):
    return preparateur["transformeur"].get_feature_names_out().tolist()

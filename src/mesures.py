"""La métrique, la barre de bruit, le plancher. Ne lit rien sur le disque."""
import numpy as np

import config


def cout_moyen(refus, cible):
    """Étape 1.11 : coût moyen par dossier. refus = 1 si on refuse, 0 si on accorde."""
    refus, cible = np.asarray(refus), np.asarray(cible)
    defauts_accordes = ((refus == 0) & (cible == 1)).sum()
    bons_refuses = ((refus == 1) & (cible == 0)).sum()
    return float((config.COUT_DEFAUT_ACCORDE * defauts_accordes
                  + config.COUT_BON_CLIENT_REFUSE * bons_refuses) / len(cible))


def decider(proba, seuil=config.SEUIL_COUT):
    """Refuser dès que la probabilité de défaut atteint le seuil de coût 1/11 (étape 1.12)."""
    return (np.asarray(proba) >= seuil).astype("int8")


def plancher(cible):
    """Étape 1.10 : la règle « tout accorder », sans aucune variable."""
    return cout_moyen(np.zeros(len(cible)), cible)


def barre_de_bruit(refus, cible, graine=config.GRAINE, tirages=300):
    """Écart-type du coût quand on rééchantillonne les lignes de contrôle (avec remise)."""
    refus, cible = np.asarray(refus), np.asarray(cible)
    generateur = np.random.default_rng(graine)
    couts = []
    for _ in range(tirages):
        t = generateur.integers(0, len(cible), len(cible))
        couts.append(cout_moyen(refus[t], cible[t]))
    return float(np.std(couts, ddof=1))


def verdict(delta, barre):
    """Règle du cours : |delta| > barre → effet réel (ou dégradation si le coût monte)."""
    if abs(delta) <= barre:
        return "dans le bruit"
    return "reel" if delta < 0 else "degrade"


def auc(proba, cible):
    """Indicateur secondaire : qualité du classement, indépendante du seuil."""
    from sklearn.metrics import roc_auc_score
    return float(roc_auc_score(cible, proba))

"""Séparer apprentissage et contrôle (étape 2.1)."""
from sklearn.model_selection import train_test_split

import config


def separer(table, graine=config.GRAINE):
    """80 % apprentissage, 20 % contrôle, stratifié sur la cible (8 % de défauts seulement)."""
    return train_test_split(table, test_size=config.PART_CONTROLE, random_state=graine,
                            stratify=table[config.CIBLE])

"""Le registre des essais (séance 4) : une fonction nommée par essai, qui décrit la mutation et rien d'autre.

Chaque essai part du contexte de référence (le modèle retenu, config.py) et n'y change qu'une seule chose.
L'attendu est écrit ici, avant tout lancement.
"""
from dataclasses import dataclass, field, replace

import config

ESSAIS = {}


@dataclass(frozen=True)
class Contexte:
    """Tout ce qui définit une mesure : modèle, paramètres, préparation, variables, seuil."""
    famille: str = config.FAMILLE
    parametres: dict = field(default_factory=lambda: dict(config.PARAMETRES))
    preparation: dict = field(default_factory=lambda: dict(config.PREPARATION))
    colonnes_retirees: tuple = ()
    colonne_bruit: bool = False
    seuil: float = config.SEUIL_COUT

    def sans_colonnes(self, colonnes):
        return replace(self, colonnes_retirees=self.colonnes_retirees + tuple(colonnes))

    def avec_parametre(self, nom, valeur):
        return replace(self, parametres={**self.parametres, nom: valeur})

    def avec_preparation(self, **options):
        return replace(self, preparation={**self.preparation, **options})

    def avec_famille(self, famille):
        return replace(self, famille=famille, parametres={})

    def avec_seuil(self, seuil):
        return replace(self, seuil=seuil)

    def avec_bruit(self):
        return replace(self, colonne_bruit=True)


def essai(nom, etape, auteur, attendu):
    def enregistrer(fonction):
        ESSAIS[nom] = {"fonction": fonction, "etape": etape, "auteur": auteur, "attendu": attendu}
        return fonction
    return enregistrer


P1, P2, P3 = "YOUSSOUFOU Malikath Reussite (P1)", "HOUNYO Charbel (P2)", "AKPOTIN Fresnel (P3)"


@essai("retirer_days_employed", "4.1", P1,
       "coût proche de la référence (écart inférieur à 0,005) : on ne retire qu'une variable")
def _sans_days_employed(contexte):
    """Mutation : on retire DAYS_EMPLOYED du jeu de variables."""
    return contexte.sans_colonnes(["DAYS_EMPLOYED"])


@essai("sans_indicateurs_trous", "4.2", P2,
       "légère hausse du coût, d'environ 0,003 : le modèle ne sait plus qu'une valeur manquait")
def _sans_indicateurs(contexte):
    """Mutation : on défait la décision « indicateur de trou » (séance 2, étape 3.1)."""
    return contexte.avec_preparation(indicateurs=False)


@essai("feuilles_10", "4.3", P3,
       "hausse du coût d'environ 0,003 : des feuilles de 10 au lieu de 20 collent davantage au bruit")
def _feuilles_10(contexte):
    """Mutation : min_samples_leaf du boosting passe de 20 (défaut) à 10."""
    return contexte.avec_parametre("min_samples_leaf", 10)


@essai("profondeur_4", "4.4", P1,
       "hausse du coût d'environ 0,005 : des arbres de profondeur 4 captent moins d'interactions")
def _profondeur_4(contexte):
    """Mutation : la profondeur des arbres du boosting passe de libre à 4."""
    return contexte.avec_parametre("max_depth", 4)


@essai("famille_foret", "4.5", P2,
       "hausse du coût d'environ 0,02 : à préparation égale, la forêt coûtait 0,556 contre 0,532 (séance 3)")
def _famille_foret(contexte):
    """Mutation : le boosting est remplacé par la forêt 3.9, la préparation ne change pas."""
    return contexte.avec_famille("foret")


@essai("encodage_cible", "4.6", P3,
       "baisse du coût d'environ 0,002 : un taux de défaut par modalité est un ordre qui a du sens")
def _encodage_cible(contexte):
    """Mutation : l'ordinal est remplacé par l'encodage par la cible."""
    return contexte.avec_preparation(encodage="cible")


@essai("seuil_050", "4.7", P1,
       "forte hausse du coût, d'environ +0,25 : au seuil 0,50 on ne refuse presque plus personne")
def _seuil_050(contexte):
    """Mutation : le seuil de décision passe de 1/11 à 0,50."""
    return contexte.avec_seuil(0.50)


@essai("colonne_bruit", "4.8", P3,
       "aucun effet : |delta| inférieur à la barre de bruit, la colonne ne porte aucune information")
def _colonne_bruit(contexte):
    """Mutation : on ajoute une colonne de bruit pur, sans lien avec le défaut."""
    return contexte.avec_bruit()

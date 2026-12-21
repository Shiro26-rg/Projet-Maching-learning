"""Construire et entraîner un modèle, prédire. Aucune préparation ici."""
import joblib
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier

# Les quatre familles de la séance 3, avec les réglages de leur porteur.
FAMILLES = {
    "logistique": lambda graine, **p: LogisticRegression(**{"max_iter": 1000, **p}),            # 3.7
    "arbre": lambda graine, **p: DecisionTreeClassifier(                                        # 3.8
        **{"random_state": graine, "class_weight": "balanced", **p}),
    "foret": lambda graine, **p: RandomForestClassifier(                                        # 3.9
        **{"n_estimators": 100, "max_depth": 12, "min_samples_leaf": 50, "max_features": "sqrt",
           "n_jobs": -1, "random_state": graine, **p}),
    "boosting": lambda graine, **p: HistGradientBoostingClassifier(                             # 3.10
        **{"max_iter": 100, "learning_rate": 0.1, "random_state": graine, **p}),
}


def construire(famille, graine, parametres=None):
    return FAMILLES[famille](graine, **(parametres or {}))


def entrainer(x_train, y_train, graine, famille="boosting", parametres=None):
    modele = construire(famille, graine, parametres)
    modele.fit(x_train, y_train)
    return modele


def predire_proba(modele, x):
    """Probabilité de défaut (TARGET = 1)."""
    return modele.predict_proba(x)[:, list(modele.classes_).index(1)]


def enregistrer(objet, chemin):
    chemin.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(objet, chemin)


def charger(chemin):
    return joblib.load(chemin)

"""Écrire soumission.csv et essais.csv, tracer. Aucune modélisation."""
import shutil

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

import config  # noqa: E402

COLONNES_ESSAIS = ["date", "etape", "nom", "attendu", "reference", "obtenu", "delta", "barre", "verdict", "auteur"]


def ecrire_soumission(identifiants, decisions):
    """sorties/soumission.csv, copié à la racine du dépôt comme le demande le carnet de démarrage."""
    config.SORTIES.mkdir(exist_ok=True)
    pd.DataFrame({config.IDENTIFIANT: identifiants, config.CIBLE: decisions}).to_csv(
        config.CHEMIN_SOUMISSION, index=False)
    shutil.copyfile(config.CHEMIN_SOUMISSION, config.CHEMIN_SOUMISSION_RACINE)
    print(f"écrit : {config.CHEMIN_SOUMISSION.relative_to(config.RACINE)} ({len(decisions):,} lignes, "
          f"{decisions.mean():.1%} de refus) et sa copie soumission.csv à la racine")


def ajouter_essai(ligne):
    """Ajoute une ligne à sorties/essais.csv (le fichier est créé s'il n'existe pas)."""
    config.SORTIES.mkdir(exist_ok=True)
    nouveau = not config.CHEMIN_ESSAIS.is_file()
    pd.DataFrame([ligne], columns=COLONNES_ESSAIS).to_csv(
        config.CHEMIN_ESSAIS, mode="a", header=nouveau, index=False)


def tracer_scores(scores, nom_fichier="scores_controle.png"):
    """Barres horizontales du coût moyen sur le contrôle, avec la barre de bruit."""
    config.DOSSIER_FIGURES.mkdir(parents=True, exist_ok=True)
    noms = list(scores)
    couts = [scores[n]["cout"] for n in noms]
    barres = [scores[n]["barre"] for n in noms]
    fig, ax = plt.subplots(figsize=(7, 1 + 0.6 * len(noms)))
    ax.barh(noms, couts, xerr=barres, color=["#9aa5b1" if "plancher" in n else "#2f6db5" for n in noms])
    for i, cout in enumerate(couts):
        ax.text(cout + 0.01, i, f"{cout:.3f}", va="center")
    ax.set_xlabel("coût moyen par dossier sur le contrôle (plus bas = mieux)")
    ax.set_xlim(0, max(couts) * 1.2)
    ax.invert_yaxis()
    fig.tight_layout()
    chemin = config.DOSSIER_FIGURES / nom_fichier
    fig.savefig(chemin, dpi=120)
    plt.close(fig)
    print(f"figure : {chemin.relative_to(config.RACINE)}")

"""Point d'entrée du projet Home Credit (groupe 9).

    python main.py                          tout le pipeline : prépare, entraîne, mesure, écrit la soumission
    python main.py --etape inventaire       seulement l'inventaire et le contrôle qualité
    python main.py --etape preparer         seulement la préparation       → sorties/table_preparee.parquet
    python main.py --etape entrainer        entraînement + score contrôle  → sorties/modele.pkl
    python main.py --etape predire          prédiction depuis le modèle    → sorties/soumission.csv
    python main.py --etape essai --nom X    lance l'essai X                → une ligne dans sorties/essais.csv
    python main.py --etape essai --nom tous lance les huit essais du registre
    python main.py --graine 7               change la graine, sans changer de code
"""
import argparse
import time
from datetime import date

import numpy as np
import pandas as pd

import config
from src import decoupage, donnees, essais, mesures, modeles, preparation, rapport


def charger_et_separer(graine):
    train = donnees.controler(donnees.charger(config.CHEMIN_TRAIN))
    colonnes = donnees.colonnes_variables(train)
    colonnes_cat = train[colonnes].select_dtypes(exclude="number").columns.tolist()
    apprentissage, controle = decoupage.separer(train, graine)
    return apprentissage, controle, colonnes, colonnes_cat


def mesurer(contexte, apprentissage, controle, colonnes, colonnes_cat, graine):
    """Une mesure complète : préparation apprise sur l'apprentissage, modèle, coût sur le contrôle."""
    colonnes = [c for c in colonnes if c not in contexte.colonnes_retirees]
    if contexte.colonne_bruit:
        bruit = np.random.default_rng(7)
        apprentissage = apprentissage.assign(BRUIT_ALEATOIRE=bruit.normal(size=len(apprentissage)))
        controle = controle.assign(BRUIT_ALEATOIRE=bruit.normal(size=len(controle)))
        colonnes = colonnes + ["BRUIT_ALEATOIRE"]

    x_train, preparateur = preparation.ajuster(apprentissage, colonnes, colonnes_cat, graine,
                                               **contexte.preparation)          # ajusté sur le train SEUL
    modele = modeles.entrainer(x_train, apprentissage[config.CIBLE].to_numpy(), graine,
                               contexte.famille, contexte.parametres)
    x_ctrl = preparation.appliquer(preparateur, controle)                      # appliqué, jamais réajusté
    proba = modeles.predire_proba(modele, x_ctrl)
    cible = controle[config.CIBLE].to_numpy()
    refus = mesures.decider(proba, contexte.seuil)
    return {"cout": mesures.cout_moyen(refus, cible), "barre": mesures.barre_de_bruit(refus, cible, graine),
            "part_refusee": float(refus.mean()), "auc": mesures.auc(proba, cible),
            "modele": modele, "preparateur": preparateur}


def etape_inventaire(graine):
    train = donnees.charger(config.CHEMIN_TRAIN)
    test = donnees.charger(config.CHEMIN_TEST)
    donnees.inventaire(train, test)
    donnees.controler(train)
    print("contrôle qualité : cible binaire, identifiants uniques ✓")


def etape_preparer(graine):
    apprentissage, controle, colonnes, colonnes_cat = charger_et_separer(graine)
    x_train, preparateur = preparation.ajuster(apprentissage, colonnes, colonnes_cat, graine, **config.PREPARATION)
    x_ctrl = preparation.appliquer(preparateur, controle)
    noms = preparation.noms_colonnes(preparateur)
    table = pd.concat([
        pd.DataFrame(x_train, columns=noms).assign(partie="apprentissage",
                                                   **{config.CIBLE: apprentissage[config.CIBLE].to_numpy()}),
        pd.DataFrame(x_ctrl, columns=noms).assign(partie="controle",
                                                  **{config.CIBLE: controle[config.CIBLE].to_numpy()}),
    ], ignore_index=True)
    config.SORTIES.mkdir(exist_ok=True)
    table.to_parquet(config.CHEMIN_TABLE_PREPAREE, index=False)
    print(f"écrit : {config.CHEMIN_TABLE_PREPAREE.relative_to(config.RACINE)} "
          f"({len(table):,} lignes × {len(noms)} colonnes préparées)")


def etape_entrainer(graine):
    apprentissage, controle, colonnes, colonnes_cat = charger_et_separer(graine)
    resultat = mesurer(essais.Contexte(), apprentissage, controle, colonnes, colonnes_cat, graine)
    plancher = mesures.plancher(controle[config.CIBLE])
    print(f"modèle : {config.FAMILLE} · seuil de refus {config.SEUIL_COUT:.4f} (coûts 10:1)")
    print(f"coût moyen sur le contrôle : {resultat['cout']:.4f} (barre de bruit {resultat['barre']:.4f}) "
          f"· plancher « tout accorder » : {plancher:.4f}")
    print(f"part refusée : {resultat['part_refusee']:.1%} · AUC : {resultat['auc']:.4f}")
    modeles.enregistrer({"modele": resultat["modele"], "preparateur": resultat["preparateur"],
                         "seuil": config.SEUIL_COUT, "graine": graine}, config.CHEMIN_MODELE)
    print(f"écrit : {config.CHEMIN_MODELE.relative_to(config.RACINE)}")
    rapport.tracer_scores({"plancher — tout accorder": {"cout": plancher, "barre": 0.0},
                           f"{config.FAMILLE} (modèle retenu)": resultat})


def etape_predire(graine):
    if not config.CHEMIN_MODELE.is_file():
        raise SystemExit("pas de modèle enregistré : lancer d'abord  python main.py --etape entrainer")
    sauvegarde = modeles.charger(config.CHEMIN_MODELE)
    test = donnees.charger(config.CHEMIN_TEST)
    proba = modeles.predire_proba(sauvegarde["modele"], preparation.appliquer(sauvegarde["preparateur"], test))
    rapport.ecrire_soumission(test[config.IDENTIFIANT].to_numpy(), mesures.decider(proba, sauvegarde["seuil"]))


def etape_essai(graine, nom):
    noms = list(essais.ESSAIS) if nom == "tous" else [nom]
    inconnus = [n for n in noms if n not in essais.ESSAIS]
    if inconnus:
        raise SystemExit(f"essai inconnu : {inconnus}. Essais disponibles : {', '.join(essais.ESSAIS)}")
    apprentissage, controle, colonnes, colonnes_cat = charger_et_separer(graine)
    reference = mesurer(essais.Contexte(), apprentissage, controle, colonnes, colonnes_cat, graine)
    print(f"référence ({config.FAMILLE}) : coût {reference['cout']:.4f} · barre {reference['barre']:.4f}")
    for n in noms:
        fiche = essais.ESSAIS[n]
        print(f"\n{fiche['etape']} {n} — attendu : {fiche['attendu']}")
        resultat = mesurer(fiche["fonction"](essais.Contexte()), apprentissage, controle, colonnes,
                           colonnes_cat, graine)
        delta = resultat["cout"] - reference["cout"]
        ligne = {"date": date.today().isoformat(), "etape": fiche["etape"], "nom": n,
                 "attendu": fiche["attendu"], "reference": round(reference["cout"], 4),
                 "obtenu": round(resultat["cout"], 4), "delta": round(delta, 4),
                 "barre": round(reference["barre"], 4), "verdict": mesures.verdict(delta, reference["barre"]),
                 "auteur": fiche["auteur"]}
        rapport.ajouter_essai(ligne)
        print(f"   obtenu {ligne['obtenu']:.4f} · delta {delta:+.4f} · barre {ligne['barre']:.4f} "
              f"→ {ligne['verdict']}")
    print(f"\nlignes ajoutées à {config.CHEMIN_ESSAIS.relative_to(config.RACINE)}")


ETAPES = {"inventaire": etape_inventaire, "preparer": etape_preparer,
          "entrainer": etape_entrainer, "predire": etape_predire}


def main():
    parser = argparse.ArgumentParser(
        description="Projet Home Credit (groupe 9) : accorder ou refuser un crédit.",
        epilog="Essais disponibles : " + ", ".join(essais.ESSAIS) + ", ou « tous ».")
    parser.add_argument("--etape", choices=[*ETAPES, "essai"],
                        help="une seule étape du pipeline (par défaut : tout le pipeline)")
    parser.add_argument("--nom", help="nom de l'essai à lancer, avec --etape essai")
    parser.add_argument("--graine", type=int, default=config.GRAINE, help="graine aléatoire (défaut : 42)")
    args = parser.parse_args()

    debut = time.perf_counter()
    if args.etape == "essai":
        if not args.nom:
            parser.error("--etape essai demande --nom <nom> (ou --nom tous)")
        etape_essai(args.graine, args.nom)
    elif args.etape:
        ETAPES[args.etape](args.graine)
    else:
        etape_entrainer(args.graine)
        etape_predire(args.graine)
    print(f"\ntemps total : {time.perf_counter() - debut:.0f} s")


if __name__ == "__main__":
    main()

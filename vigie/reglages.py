"""Seuils adaptés à une personne, calculés à partir d'un enregistrement guidé."""

import json
from pathlib import Path

import numpy as np

DOSSIER = Path(__file__).resolve().parent.parent / "reglages"
FICHIER = DOSSIER / "seuils.json"


def calculer(yeux: dict[str, list[float]]) -> tuple[dict[str, float], list[str]]:
    """Place chaque seuil à mi-chemin entre les yeux ouverts et les yeux fermés.

    `yeux` donne les ouvertures mesurées à chaque étape. Renvoie les seuils et les
    remarques à afficher.
    """
    seuils, remarques = {}, []
    if not yeux.get("normal"):
        return seuils, ["Visage non détecté pendant la première étape."]
    normale = np.percentile(yeux["normal"], 75)
    etapes = [("ratio", "normal", "yeux_fermes", 0.35, 0.70),
              ("ratio_tete_baissee", "lecture", "yeux_fermes_tete_baissee", 0.30, 0.65)]
    for nom, ouverts, fermes, mini, maxi in etapes:
        if not yeux.get(ouverts) or not yeux.get(fermes):
            remarques.append(f"Pas assez de mesures pour « {fermes} », seuil par défaut gardé.")
            continue
        # On écarte les clignements d'un côté, les yeux entrouverts de l'autre.
        bas = np.percentile(yeux[ouverts], 15) / normale
        haut = np.percentile(yeux[fermes], 75) / normale
        if bas - haut < 0.08:
            remarques.append(f"« {ouverts} » et « {fermes} » donnent des mesures trop proches "
                             f"({bas:.0%} et {haut:.0%}), seuil par défaut gardé.")
            continue
        seuils[nom] = round(float(np.clip((bas + haut) / 2, mini, maxi)), 3)
    return seuils, remarques


def enregistrer(seuils: dict[str, float]) -> None:
    DOSSIER.mkdir(exist_ok=True)
    FICHIER.write_text(json.dumps(seuils, indent=2), encoding="utf-8")


def lire() -> dict[str, float]:
    return json.loads(FICHIER.read_text(encoding="utf-8")) if FICHIER.exists() else {}

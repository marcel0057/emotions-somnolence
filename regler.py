"""Règle les seuils sur ton visage : suis la voix pendant une minute environ.

Seules des mesures sont enregistrées (reglages/mesures.csv), jamais d'image.
"""

import argparse
import csv
import time
import wave

import cv2

from vigie import reglages
from vigie.alerte import SONS, jouer
from vigie.analyse import Analyse
from vigie.ecran import BLANC, VERT, ecrire, images

TITRE = "Reglage"
ETAPES = [  # nom de l'étape et du son, texte affiché, durée de la mesure
    ("normal", "Regarde l'écran normalement", 6),
    ("yeux_fermes", "Ferme les yeux jusqu'au bip", 5),
    ("lecture", "Baisse la tête, comme pour lire", 6),
    ("yeux_fermes_tete_baissee", "Tête baissée, ferme les yeux jusqu'au bip", 5),
    ("baillement", "Redresse-toi et bâille, sans la main", 6),
    ("baillement_main", "Bâille avec la main devant la bouche", 6),
    ("colere", "Fais une tête de colère", 5),
]
COLONNES = ["etape", "instant", "yeux", "inclinaison", "bouche", "main", "expression"]


def duree(son) -> float:
    with wave.open(str(son)) as fichier:
        return fichier.getnframes() / fichier.getframerate()


def filmer(source: str):
    """Déroule les étapes et renvoie les mesures, ou None si on quitte avant la fin."""
    analyse, lignes = Analyse(avec_identite=False), []
    numero, debut, fin = -1, 0.0, 0.0
    for image, instant in images(source):
        if instant >= fin:
            if 0 <= numero:
                jouer(SONS / "consignes" / "bip.wav")
                time.sleep(0.4)
            numero += 1
            if numero == len(ETAPES):
                break
            son = SONS / "consignes" / f"{ETAPES[numero][0]}.wav"
            jouer(son)
            debut = instant + duree(son) + 1.0  # le temps d'écouter et de se placer
            fin = debut + ETAPES[numero][2]
        etape, texte, _ = ETAPES[numero]
        _, _, infos = analyse.traiter(image, instant)
        mesure = analyse.derniere_mesure
        if instant >= debut:
            lignes.append([etape, round(instant, 3), mesure.yeux, mesure.inclinaison,
                           mesure.bouche, int(analyse.mains.resultat),
                           infos[0]["emotion"] if infos else ""])
        etat = "mesure en cours" if instant >= debut else "prépare-toi"
        cv2.imshow(TITRE, ecrire(image, [(texte, 15, 15, BLANC, 20), (etat, 15, 50, VERT, 16)]))
        if cv2.waitKey(1) & 0xFF in (27, ord("q")):
            return None
    cv2.destroyAllWindows()
    return lignes


def main():
    options = argparse.ArgumentParser(description=__doc__)
    options.add_argument("--source", default="0", help="numéro de caméra")
    lignes = filmer(options.parse_args().source)
    if not lignes:
        raise SystemExit("Réglage interrompu, rien n'a été changé.")

    reglages.DOSSIER.mkdir(exist_ok=True)
    chemin = reglages.DOSSIER / "mesures.csv"
    with chemin.open("w", newline="", encoding="utf-8") as fichier:
        csv.writer(fichier).writerows([COLONNES, *lignes])
    yeux: dict[str, list[float]] = {}
    for etape, _, ouverture, *_ in lignes:
        if ouverture is not None:
            yeux.setdefault(etape, []).append(ouverture)
    seuils, remarques = reglages.calculer(yeux)
    reglages.enregistrer(seuils)
    jouer(SONS / "consignes" / "fin.wav")
    print("Seuils enregistrés :", seuils or "aucun, les valeurs par défaut sont gardées")
    for remarque in remarques:
        print("-", remarque)
    time.sleep(2)  # laisse finir le message


if __name__ == "__main__":
    main()

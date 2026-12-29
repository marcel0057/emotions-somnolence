"""Apprend à reconnaître une personne, avec son accord.

Seule une suite de nombres est gardée, dans le dossier visages/ de ce PC.
Pour oublier quelqu'un, il suffit de supprimer son fichier.
"""

import argparse
import re

import cv2

from vigie.ecran import BLANC, ecrire, images
from vigie.identite import Annuaire
from vigie.visages import DetecteurVisages


def main():
    options = argparse.ArgumentParser(description=__doc__)
    options.add_argument("nom")
    options.add_argument("--source", default="0")
    options.add_argument("--nombre", type=int, default=20, help="nombre d'images à garder")
    options.add_argument("--sans-fenetre", action="store_true")
    args = options.parse_args()
    if not re.fullmatch(r"[\w -]+", args.nom):
        raise SystemExit("Le nom ne peut contenir que des lettres, chiffres, espaces et tirets.")

    detecteur, annuaire = DetecteurVisages(), Annuaire()
    empreintes, prochaine = [], 0.0
    for image, instant in images(args.source):
        visages = detecteur.detecter(image)
        if len(visages) == 1 and instant >= prochaine:
            empreintes.append(annuaire.empreinte(image, visages[0]))
            prochaine = instant + 0.25
        if len(empreintes) >= args.nombre:
            break
        if not args.sans_fenetre:
            seul = len(visages) == 1
            conseil = "Tourne doucement la tête" if seul else "Un seul visage à la fois"
            cv2.imshow("Enregistrement", ecrire(
                image, [(f"{conseil}  {len(empreintes)}/{args.nombre}", 10, 10, BLANC, 20)]))
            if cv2.waitKey(1) & 0xFF in (27, ord("q")):
                raise SystemExit("Annulé, rien n'a été enregistré.")
    if len(empreintes) < 3:
        raise SystemExit("Pas assez d'images avec un visage bien visible.")
    print("Enregistré :", annuaire.enregistrer(args.nom, empreintes))


if __name__ == "__main__":
    main()

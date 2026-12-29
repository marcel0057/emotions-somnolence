"""Démo webcam. Q ou Échap pour quitter, C pour refaire le calibrage."""

import argparse
import sys
import threading
import time

import cv2

from vigie.analyse import Analyse
from vigie.ecran import images

TITRE = "Emotions et somnolence"


def biper():
    if sys.platform == "win32":
        import winsound
        winsound.Beep(1000, 400)
    else:
        print("\a", end="", flush=True)


def main():
    options = argparse.ArgumentParser(description=__doc__)
    options.add_argument("--source", default="0", help="numéro de caméra ou fichier vidéo")
    options.add_argument("--sortie", help="enregistrer le résultat dans ce fichier .mp4")
    options.add_argument("--sans-fenetre", action="store_true", help="ne rien afficher")
    options.add_argument("--sans-identite", action="store_true",
                         help="ne pas chercher à reconnaître la personne")
    args = options.parse_args()

    analyse = Analyse(avec_identite=not args.sans_identite)
    video, prochain_bip, total, phases = None, 0.0, 0, set()
    debut = time.perf_counter()
    for image, instant in images(args.source):
        rendu, etat, _ = analyse.traiter(image, instant)
        total += 1
        if etat:
            phases.add(etat.phase)
            if etat.phase == "endormi" and instant >= prochain_bip:
                threading.Thread(target=biper, daemon=True).start()
                prochain_bip = instant + 1
        if args.sortie:
            if video is None:
                hauteur, largeur = rendu.shape[:2]
                format_mp4 = cv2.VideoWriter_fourcc(*"mp4v")
                video = cv2.VideoWriter(args.sortie, format_mp4, 25, (largeur, hauteur))
            video.write(rendu)
        if not args.sans_fenetre:
            cv2.imshow(TITRE, rendu)
            touche = cv2.waitKey(1) & 0xFF
            if touche in (27, ord("q")):
                break
            if touche == ord("c"):
                analyse.somnolence.recommencer()
    if video:
        video.release()
    if not args.sans_fenetre:
        cv2.destroyAllWindows()
    if total:
        print(f"{total} images, {total / (time.perf_counter() - debut):.0f} images/s")
        print("États observés :", ", ".join(sorted(phases)) or "aucun visage")


if __name__ == "__main__":
    main()

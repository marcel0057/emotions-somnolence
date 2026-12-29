"""Mesure le modèle d'émotions sur des images classées par dossier.

    images/colère/001.jpg
    images/joie/002.jpg ...

Les noms anglais de FER2013 et de RAF-DB (angry, happy...) sont acceptés aussi.
"""

import argparse
import json
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import ConfusionMatrixDisplay, classification_report

from vigie.emotions import EMOTIONS, ClassifieurEmotions
from vigie.visages import DetecteurVisages

ANGLAIS = {"angry": "colère", "anger": "colère", "disgust": "dégoût", "fear": "peur",
           "fearful": "peur", "happy": "joie", "happiness": "joie", "neutral": "neutre",
           "sad": "tristesse", "sadness": "tristesse", "surprise": "surprise",
           "surprised": "surprise"}


def lire(fichier: Path) -> np.ndarray | None:
    # imread échoue sous Windows quand le chemin contient un accent.
    return cv2.imdecode(np.fromfile(fichier, np.uint8), cv2.IMREAD_COLOR)


def main():
    options = argparse.ArgumentParser(description=__doc__,
                                      formatter_class=argparse.RawDescriptionHelpFormatter)
    options.add_argument("dossier", type=Path)
    options.add_argument("--resultats", type=Path, default=Path("resultats"))
    args = options.parse_args()

    detecteur, classifieur = DetecteurVisages(0.6), ClassifieurEmotions()
    vraies, predites, sans_visage = [], [], 0
    for sous_dossier in sorted(d for d in args.dossier.iterdir() if d.is_dir()):
        nom = sous_dossier.name.lower()
        emotion = ANGLAIS.get(nom, nom)
        if emotion not in EMOTIONS:
            print(f"Dossier ignoré : {sous_dossier.name}")
            continue
        for fichier in sorted(sous_dossier.iterdir()):
            image = lire(fichier) if fichier.suffix.lower() in {".jpg", ".jpeg", ".png"} else None
            if image is None:
                continue
            if max(image.shape[:2]) < 200:  # petites images de FER2013 (48 x 48)
                image = cv2.resize(image, None, fx=4, fy=4, interpolation=cv2.INTER_CUBIC)
                image = cv2.copyMakeBorder(image, 40, 40, 40, 40, cv2.BORDER_REPLICATE)
            visages = detecteur.detecter(image)
            if not len(visages):
                sans_visage += 1
                continue
            visage = max(visages, key=lambda v: v[2] * v[3])
            vraies.append(EMOTIONS.index(emotion))
            predites.append(int(classifieur.probabilites(image, visage).argmax()))
    if not vraies:
        raise SystemExit("Aucune image exploitable dans ce dossier.")

    presentes = sorted(set(vraies) | set(predites))
    noms = [EMOTIONS[i] for i in presentes]
    choix = {"labels": presentes, "target_names": noms, "zero_division": 0}
    print(classification_report(vraies, predites, **choix))
    print(f"Images sans visage détecté, non comptées : {sans_visage}")
    args.resultats.mkdir(parents=True, exist_ok=True)
    rapport = classification_report(vraies, predites, **choix, output_dict=True)
    rapport["images_sans_visage"] = sans_visage
    (args.resultats / "scores.json").write_text(
        json.dumps(rapport, ensure_ascii=False, indent=2), encoding="utf-8")
    ConfusionMatrixDisplay.from_predictions(
        vraies, predites, labels=presentes, display_labels=noms, normalize="true",
        values_format=".0%", cmap="Blues", xticks_rotation=45)
    plt.xlabel("Émotion prédite")
    plt.ylabel("Émotion réelle")
    plt.tight_layout()
    plt.savefig(args.resultats / "matrice_confusion.png", dpi=150)


if __name__ == "__main__":
    main()

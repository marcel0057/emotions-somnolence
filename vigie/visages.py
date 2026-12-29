"""Détection, alignement et suivi des visages."""

from dataclasses import dataclass, field

import cv2
import numpy as np

from .modeles import chemin

# Position des yeux, du nez et de la bouche dans une image de 112 x 112.
# Tous les visages sont ramenés sur ce gabarit avant d'être analysés.
GABARIT = np.float32(
    [[38.2946, 51.6963], [73.5318, 51.5014], [56.0252, 71.7366],
     [41.5493, 92.3655], [70.7299, 92.2041]]
)


class DetecteurVisages:
    """YuNet : renvoie un tableau (n, 15) = boîte, 5 points, score."""

    def __init__(self, seuil: float = 0.8):
        self.reseau = cv2.FaceDetectorYN.create(chemin("detection"), "", (320, 320), seuil)

    def detecter(self, image: np.ndarray) -> np.ndarray:
        hauteur, largeur = image.shape[:2]
        self.reseau.setInputSize((largeur, hauteur))
        _, visages = self.reseau.detect(image)
        return np.empty((0, 15), np.float32) if visages is None else visages


def aligner(image: np.ndarray, visage: np.ndarray) -> np.ndarray:
    """Redresse et recadre un visage en 112 x 112."""
    # Rotation, zoom et translation (a, b, tx, ty) qui rapprochent le plus les
    # 5 points du gabarit, au sens des moindres carrés.
    x, y = visage[4:14].reshape(5, 2).T.astype(np.float64)
    zero, un = np.zeros(5), np.ones(5)
    systeme = np.vstack([np.column_stack([x, -y, un, zero]),
                         np.column_stack([y, x, zero, un])])
    a, b, tx, ty = np.linalg.lstsq(systeme, GABARIT.T.ravel(), rcond=None)[0]
    return cv2.warpAffine(image, np.array([[a, -b, tx], [b, a, ty]]), (112, 112))


@dataclass
class Piste:
    """Un visage suivi d'une image à l'autre."""

    numero: int
    visage: np.ndarray
    absences: int = 0
    memoire: dict = field(default_factory=dict)

    @property
    def centre(self) -> np.ndarray:
        return self.visage[:2] + self.visage[2:4] / 2


class Suivi:
    """Associe chaque visage détecté à la piste la plus proche."""

    def __init__(self, absences_max: int = 15):
        self.pistes: list[Piste] = []
        self.absences_max = absences_max
        self._suivant = 1

    def mettre_a_jour(self, visages: np.ndarray) -> list[Piste]:
        paires = []
        for i, piste in enumerate(self.pistes):
            for j, visage in enumerate(visages):
                centre = visage[:2] + visage[2:4] / 2
                distance = np.linalg.norm(piste.centre - centre)
                if distance < max(piste.visage[2], visage[2]):
                    paires.append((distance, i, j))

        pistes_prises, visages_pris = set(), set()
        for _, i, j in sorted(paires):
            if i in pistes_prises or j in visages_pris:
                continue
            self.pistes[i].visage = visages[j]
            self.pistes[i].absences = 0
            pistes_prises.add(i)
            visages_pris.add(j)

        for i, piste in enumerate(self.pistes):
            if i not in pistes_prises:
                piste.absences += 1
        self.pistes = [p for p in self.pistes if p.absences <= self.absences_max]

        for j, visage in enumerate(visages):
            if j not in visages_pris:
                self.pistes.append(Piste(self._suivant, visage))
                self._suivant += 1
        return [p for p in self.pistes if p.absences == 0]

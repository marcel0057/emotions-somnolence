"""Détection, recadrage et suivi des visages."""

from dataclasses import dataclass, field

import cv2
import numpy as np

from .modeles import chemin


class DetecteurVisages:
    """YuNet : renvoie un tableau (n, 15) = boîte, 5 points, score."""

    def __init__(self, seuil: float = 0.8):
        self.reseau = cv2.FaceDetectorYN.create(chemin("detection"), "", (320, 320), seuil)

    def detecter(self, image: np.ndarray) -> np.ndarray:
        hauteur, largeur = image.shape[:2]
        self.reseau.setInputSize((largeur, hauteur))
        _, visages = self.reseau.detect(image)
        return np.empty((0, 15), np.float32) if visages is None else visages


def recadrer(image: np.ndarray, visage: np.ndarray, taille: int) -> np.ndarray:
    """Découpe un carré autour du visage, tourné pour que les yeux soient à l'horizontale."""
    x, y, largeur, hauteur = visage[:4]
    oeil_1, oeil_2 = visage[4:6], visage[6:8]
    dx, dy = oeil_2 - oeil_1
    angle = float(np.degrees(np.arctan2(dy, dx)))
    zoom = taille / (1.2 * max(largeur, hauteur))  # un peu de marge autour du visage
    centre = (float(x + largeur / 2), float(y + hauteur / 2))
    transformation = cv2.getRotationMatrix2D(centre, angle, float(zoom))
    transformation[:, 2] += taille / 2 - np.array(centre)
    return cv2.warpAffine(image, transformation, (taille, taille), flags=cv2.INTER_AREA,
                          borderMode=cv2.BORDER_REPLICATE)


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

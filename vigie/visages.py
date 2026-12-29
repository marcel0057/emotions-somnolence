"""Détection et alignement des visages."""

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

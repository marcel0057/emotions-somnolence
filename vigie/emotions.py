"""Classification de l'expression du visage en 7 classes."""

import cv2
import numpy as np

from .modeles import chemin
from .visages import aligner

EMOTIONS = ["colère", "dégoût", "peur", "joie", "neutre", "tristesse", "surprise"]


def softmax(scores: np.ndarray) -> np.ndarray:
    exponentielle = np.exp(scores - scores.max())
    return exponentielle / exponentielle.sum()


class ClassifieurEmotions:
    """MobileFaceNet pré-entraîné, publié dans OpenCV Zoo."""

    def __init__(self):
        self.reseau = cv2.dnn.readNet(chemin("emotion"))

    def probabilites(self, image: np.ndarray, visage: np.ndarray | None = None) -> np.ndarray:
        """`visage` est la ligne YuNet ; None si l'image est déjà alignée."""
        if visage is not None:
            image = aligner(image, visage)
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB).astype(np.float32) / 255
        image = (image - 0.5) / 0.5
        self.reseau.setInput(cv2.dnn.blobFromImage(image), "data")
        return softmax(self.reseau.forward("label").ravel())


class Lissage:
    """Moyenne glissante des probabilités, pour éviter que l'étiquette clignote.

    Le poids dépend du temps écoulé : le résultat est le même à 10 ou 30 images/s.
    """

    def __init__(self, duree: float = 0.5, seuil: float = 0.45):
        self.duree = duree
        self.seuil = seuil
        self.valeurs: np.ndarray | None = None
        self.instant = 0.0

    def ajouter(self, probabilites: np.ndarray, instant: float) -> tuple[str, float]:
        if self.valeurs is None:
            self.valeurs = probabilites
        else:
            poids = 1 - np.exp(-(instant - self.instant) / self.duree)
            self.valeurs = (1 - poids) * self.valeurs + poids * probabilites
        self.instant = instant
        i = int(self.valeurs.argmax())
        confiance = float(self.valeurs[i])
        return (EMOTIONS[i] if confiance >= self.seuil else "incertain"), confiance

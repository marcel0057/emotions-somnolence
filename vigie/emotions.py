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

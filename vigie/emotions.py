"""Classification de l'expression du visage en 7 classes."""

import cv2
import numpy as np

from .modeles import chemin
from .visages import recadrer

EMOTIONS = ["colère", "dégoût", "peur", "joie", "neutre", "tristesse", "surprise"]


def softmax(scores: np.ndarray) -> np.ndarray:
    exponentielle = np.exp(scores - scores.max())
    return exponentielle / exponentielle.sum()


class ClassifieurEmotions:
    """EfficientNet-B0 pré-entraîné sur AffectNet, publié par A. Savchenko (HSEmotion)."""

    TAILLE = 224
    MOYENNE, ECART = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)  # normalisation ImageNet
    # Ordre des sorties : colère, mépris, dégoût, peur, joie, neutre, tristesse, surprise.
    # Le mépris n'est pas affiché par ce projet.
    SORTIES = [0, 2, 3, 4, 5, 6, 7]

    def __init__(self):
        self.reseau = cv2.dnn.readNetFromONNX(chemin("emotion"))

    def probabilites(self, image: np.ndarray, visage: np.ndarray) -> np.ndarray:
        """`visage` est une ligne renvoyée par YuNet."""
        decoupe = cv2.cvtColor(recadrer(image, visage, self.TAILLE), cv2.COLOR_BGR2RGB)
        entree = (decoupe.astype(np.float32) / 255 - self.MOYENNE) / self.ECART
        self.reseau.setInput(cv2.dnn.blobFromImage(entree.astype(np.float32)))
        return softmax(self.reseau.forward().ravel()[self.SORTIES])


class Lissage:
    """Moyenne glissante des probabilités, pour éviter que l'étiquette clignote.

    Le poids dépend du temps écoulé : le résultat est le même à 10 ou 30 images/s.
    """

    def __init__(self, duree: float = 0.5, seuil: float = 0.40):
        self.duree = duree
        self.seuil = seuil
        self.valeurs: np.ndarray | None = None
        self.instant = 0.0

    def ajouter(self, probabilites: np.ndarray, instant: float) -> None:
        if self.valeurs is None:
            self.valeurs = probabilites
        else:
            poids = 1 - np.exp(-(instant - self.instant) / self.duree)
            self.valeurs = (1 - poids) * self.valeurs + poids * probabilites
        self.instant = instant

    def lire(self) -> tuple[str, float]:
        """Expression la plus probable, ou « incertain »."""
        if self.valeurs is None:
            return "incertain", 0.0
        i = int(self.valeurs.argmax())
        confiance = float(self.valeurs[i])
        return (EMOTIONS[i] if confiance >= self.seuil else "incertain"), confiance

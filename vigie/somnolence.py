"""Détection d'endormissement à partir de l'ouverture des yeux."""

import cv2
import mediapipe as mp
import numpy as np

# Six points par œil dans le maillage MediaPipe : coin, 2 en haut, coin, 2 en bas.
OEIL_DROIT = [33, 160, 158, 133, 153, 144]
OEIL_GAUCHE = [362, 385, 387, 263, 373, 380]


def ouverture_oeil(points: np.ndarray) -> float:
    """Rapport hauteur / largeur de l'œil (EAR, Soukupová et Čech, 2016)."""
    p1, p2, p3, p4, p5, p6 = points
    hauteur = np.linalg.norm(p2 - p6) + np.linalg.norm(p3 - p5)
    return float(hauteur / (2 * np.linalg.norm(p1 - p4)))


class MesureYeux:
    """Mesure l'ouverture moyenne des deux yeux dans un visage."""

    def __init__(self):
        self.maillage = mp.solutions.face_mesh.FaceMesh(max_num_faces=1)

    def mesurer(self, image: np.ndarray) -> float | None:
        resultat = self.maillage.process(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
        if not resultat.multi_face_landmarks:
            return None
        hauteur, largeur = image.shape[:2]
        reperes = resultat.multi_face_landmarks[0].landmark
        pixels = np.array([[p.x * largeur, p.y * hauteur] for p in reperes])
        return float(np.mean([ouverture_oeil(pixels[oeil]) for oeil in (OEIL_DROIT, OEIL_GAUCHE)]))

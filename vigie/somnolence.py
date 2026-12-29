"""Détection d'endormissement : yeux fermés ou tête qui tombe."""

from collections import deque
from dataclasses import dataclass

import cv2
import mediapipe as mp
import numpy as np

# Six points par œil dans le maillage MediaPipe : coin, 2 en haut, coin, 2 en bas.
OEIL_DROIT = [33, 160, 158, 133, 153, 144]
OEIL_GAUCHE = [362, 385, 387, 263, 373, 380]
FRONT, MENTON = 10, 152


def ouverture_oeil(points: np.ndarray) -> float:
    """Rapport hauteur / largeur de l'œil (EAR, Soukupová et Čech, 2016)."""
    p1, p2, p3, p4, p5, p6 = points
    hauteur = np.linalg.norm(p2 - p6) + np.linalg.norm(p3 - p5)
    return float(hauteur / (2 * np.linalg.norm(p1 - p4)))


def inclinaison_tete(front: np.ndarray, menton: np.ndarray) -> float:
    """Angle en degrés de la ligne front-menton. Il augmente quand la tête se baisse.

    La profondeur z diminue vers la caméra : tête baissée, le front s'en approche.
    """
    _, dy, dz = menton - front
    return float(np.degrees(np.arctan2(dz, dy)))


class MesureVisage:
    """Mesure l'ouverture moyenne des yeux et l'inclinaison de la tête."""

    def __init__(self):
        self.maillage = mp.solutions.face_mesh.FaceMesh(
            max_num_faces=1, refine_landmarks=True)  # contours des paupières plus précis

    def mesurer(self, image: np.ndarray) -> tuple[float | None, float | None]:
        resultat = self.maillage.process(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
        if not resultat.multi_face_landmarks:
            return None, None
        hauteur, largeur = image.shape[:2]
        reperes = resultat.multi_face_landmarks[0].landmark
        # MediaPipe donne z à la même échelle que x.
        points = np.array([[p.x * largeur, p.y * hauteur, p.z * largeur] for p in reperes])
        yeux = (points[OEIL_DROIT, :2], points[OEIL_GAUCHE, :2])
        ouverture = np.mean([ouverture_oeil(oeil) for oeil in yeux])
        return float(ouverture), inclinaison_tete(points[FRONT], points[MENTON])


@dataclass
class Etat:
    phase: str  # "calibrage", "éveillé", "fatigué" ou "endormi"
    fermeture: float  # durée de la fermeture en cours, en secondes
    perclos: float  # part du temps yeux fermés sur la fenêtre
    tete_baissee: float = 0.0  # depuis combien de secondes la tête est baissée


class SuiviTete:
    """Chronomètre le temps passé la tête baissée.

    L'angle est comparé à celui du calibrage, car la caméra n'est pas toujours
    en face. Au-delà de 45 degrés environ, le visage n'est plus détecté : s'il
    disparaît alors que la tête descendait, on considère qu'elle est restée en bas.
    """

    def __init__(self, seuil=20.0, seuil_retour=12.0, absence_max=20.0):
        self.seuil = seuil
        self.seuil_retour = seuil_retour
        self.absence_max = absence_max
        self.reference: float | None = None  # angle de la tête droite
        self.ecart = 0.0
        self.vu = 0.0
        self.baissee_depuis: float | None = None

    def ajouter(self, inclinaison: float | None, instant: float) -> float:
        if self.reference is None:
            return 0.0
        if inclinaison is None:
            baissee = self.ecart > self.seuil_retour and instant - self.vu <= self.absence_max
        else:
            self.ecart, self.vu = inclinaison - self.reference, instant
            deja = self.baissee_depuis is not None
            baissee = self.ecart > (self.seuil_retour if deja else self.seuil)
        if not baissee:
            self.baissee_depuis = None
        elif self.baissee_depuis is None:
            self.baissee_depuis = instant
        return 0.0 if self.baissee_depuis is None else instant - self.baissee_depuis


class DetecteurSomnolence:
    """Transforme une suite de mesures en état de vigilance.

    Le seuil est propre à chaque personne : on mesure ses yeux ouverts pendant
    quelques secondes, puis on considère l'œil fermé sous 70 % de cette valeur.
    Il ne redevient ouvert qu'au-dessus de 80 % : sans cet écart, une mesure qui
    tremble autour du seuil remettrait sans cesse le chronomètre à zéro.
    La tête baissée aussi longtemps que les yeux fermés déclenche la même alerte.
    Tout est compté en secondes et non en images.
    """

    def __init__(self, calibrage=3.0, ratio=0.70, ratio_reouverture=0.80, alerte=1.5,
                 fenetre=60.0, perclos_max=0.20, recul_min=20.0):
        self.calibrage = calibrage
        self.ratio = ratio
        self.ratio_reouverture = ratio_reouverture
        self.alerte = alerte
        self.fenetre = fenetre
        self.perclos_max = perclos_max
        self.recul_min = recul_min
        self.recommencer()

    def recommencer(self):
        self.reference: float | None = None  # ouverture normale de cette personne
        self.ferme = False
        self.debut: float | None = None
        self.mesures: list[float] = []
        self.historique: deque = deque()  # (instant, durée, fermé)
        self.precedent: float | None = None
        self.ferme_depuis: float | None = None
        self.tete = SuiviTete()
        self.angles: list[float] = []

    def ajouter(self, ouverture: float | None, instant: float,
                inclinaison: float | None = None) -> Etat:
        tete_baissee = self.tete.ajouter(inclinaison, instant)
        if ouverture is None:  # visage perdu : on ne conclut rien
            self.precedent = None
            self.ferme_depuis = None
            self.ferme = False
            if self.reference is None:
                return Etat("calibrage", 0.0, 0.0)
            phase = "endormi" if tete_baissee >= self.alerte else "éveillé"
            return Etat(phase, 0.0, self.perclos(), tete_baissee)

        if self.reference is None:
            if self.debut is None:
                self.debut = instant
            self.mesures.append(ouverture)
            if inclinaison is not None:
                self.angles.append(inclinaison)
            if instant - self.debut < self.calibrage:
                return Etat("calibrage", 0.0, 0.0)
            # Le 75e centile ignore les clignements survenus pendant le calibrage.
            self.reference = float(np.percentile(self.mesures, 75))
            if self.angles:
                self.tete.reference = float(np.median(self.angles))

        ratio = self.ratio_reouverture if self.ferme else self.ratio
        self.ferme = ouverture < ratio * self.reference
        if self.precedent is not None:
            self.historique.append((instant, instant - self.precedent, self.ferme))
        self.precedent = instant
        while self.historique and instant - self.historique[0][0] > self.fenetre:
            self.historique.popleft()

        if not self.ferme:
            self.ferme_depuis = None
        elif self.ferme_depuis is None:
            self.ferme_depuis = instant
        fermeture = 0.0 if self.ferme_depuis is None else instant - self.ferme_depuis

        perclos = self.perclos()
        recul = sum(duree for _, duree, _ in self.historique)
        if max(fermeture, tete_baissee) >= self.alerte:
            phase = "endormi"
        elif recul >= self.recul_min and perclos >= self.perclos_max:
            phase = "fatigué"
        else:
            phase = "éveillé"
        return Etat(phase, fermeture, perclos, tete_baissee)

    def perclos(self) -> float:
        total = sum(duree for _, duree, _ in self.historique)
        fermes = sum(duree for _, duree, ferme in self.historique if ferme)
        return fermes / total if total else 0.0

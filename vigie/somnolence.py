"""Détection d'endormissement : yeux fermés, tête droite ou baissée."""

from collections import deque
from dataclasses import dataclass

import cv2
import mediapipe as mp
import numpy as np

# Six points par œil dans le maillage MediaPipe : coin, 2 en haut, coin, 2 en bas.
OEIL_DROIT = [33, 160, 158, 133, 153, 144]
OEIL_GAUCHE = [362, 385, 387, 263, 373, 380]
FRONT, MENTON = 10, 152
LEVRES = [13, 14, 78, 308]  # intérieur des lèvres : haut, bas, coins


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


def ouverture_bouche(points: np.ndarray) -> float:
    """Rapport hauteur / largeur de la bouche : 0 fermée, près de 1 en bâillant."""
    haut, bas, gauche, droite = points
    return float(np.linalg.norm(haut - bas) / np.linalg.norm(gauche - droite))


@dataclass
class Mesure:
    """Ce qu'on lit sur un visage. Tout vaut None si aucun visage n'est trouvé."""

    yeux: float | None = None
    inclinaison: float | None = None
    bouche: float | None = None


class MesureVisage:
    """Mesure les yeux, la bouche et l'inclinaison de la tête."""

    def __init__(self):
        self.maillage = mp.solutions.face_mesh.FaceMesh(
            max_num_faces=1, refine_landmarks=True)  # contours des paupières plus précis

    def mesurer(self, image: np.ndarray) -> Mesure:
        resultat = self.maillage.process(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
        if not resultat.multi_face_landmarks:
            return Mesure()
        hauteur, largeur = image.shape[:2]
        reperes = resultat.multi_face_landmarks[0].landmark
        # MediaPipe donne z à la même échelle que x.
        points = np.array([[p.x * largeur, p.y * hauteur, p.z * largeur] for p in reperes])
        yeux = (points[OEIL_DROIT, :2], points[OEIL_GAUCHE, :2])
        ouverture = np.mean([ouverture_oeil(oeil) for oeil in yeux])
        return Mesure(float(ouverture), inclinaison_tete(points[FRONT], points[MENTON]),
                      ouverture_bouche(points[LEVRES, :2]))


@dataclass
class Etat:
    phase: str  # "calibrage", "éveillé", "fatigué" ou "endormi"
    fermeture: float  # durée de la fermeture en cours, en secondes
    perclos: float  # part du temps yeux fermés sur la fenêtre
    yeux: float | None = None  # ouverture par rapport à la normale (1 = grands ouverts)
    inclinaison: float = 0.0  # degrés de plus que pendant le calibrage
    baillement: bool = False  # vrai sur l'image où un bâillement est reconnu
    baillements: int = 0  # nombre sur les cinq dernières minutes


class DetecteurSomnolence:
    """Transforme une suite de mesures en état de vigilance.

    L'œil est considéré comme fermé sous 55 % de son ouverture normale, et rouvert
    au-dessus de 65 % : sans cet écart, une mesure qui tremble autour du seuil
    remettrait sans cesse le chronomètre à zéro. L'ouverture normale est propre à
    chaque personne. Elle est estimée au départ, puis corrigée en continu.

    Baisser la tête ne suffit pas à déclencher l'alerte. Au-delà de 20 degrés, les
    paupières descendent parce qu'on regarde vers le bas : si les yeux ne sont pas
    nettement fermés, on attend un peu plus longtemps. Quand la tête tombe encore,
    la perspective déforme les yeux puis le visage disparaît : on garde le dernier
    état sûr.
    """

    def __init__(self, calibrage=3.0, ratio=0.55, ratio_tete_baissee=0.45, marge=0.10,
                 nettement=0.30, alerte=1.5, alerte_tete_baissee=2.5, fenetre=60.0,
                 perclos_max=0.20, recul_min=20.0, memoire=120.0, inclinaison_max=35.0,
                 absence_max=20.0):
        self.calibrage = calibrage
        self.ratio = ratio
        self.ratio_tete_baissee = ratio_tete_baissee
        self.marge = marge
        self.nettement = nettement
        self.alerte = alerte
        self.alerte_tete_baissee = alerte_tete_baissee
        self.fenetre = fenetre
        self.perclos_max = perclos_max
        self.recul_min = recul_min
        self.memoire = memoire
        self.inclinaison_max = inclinaison_max
        self.absence_max = absence_max
        self.recommencer()

    def recommencer(self):
        self.reference: float | None = None  # ouverture normale de cette personne
        self.reference_tete = 0.0  # angle de la tête pendant le calibrage
        self.inclinaison = 0.0
        self.ferme = False
        self.debut: float | None = None
        self.ouvertes: deque = deque()  # (instant, ouverture) yeux ouverts
        self.angles: list[float] = []
        self.historique: deque = deque()  # (instant, durée, fermé)
        self.precedent: float | None = None
        self.ferme_depuis: float | None = None
        self.endormi = False
        self.mesure_sure = 0.0  # dernier instant où les yeux étaient bien visibles

    def ajouter(self, ouverture: float | None, instant: float,
                inclinaison: float | None = None, baille: bool = False) -> Etat:
        """`baille` : on ferme les yeux en bâillant, ce n'est pas un endormissement."""
        if ouverture is None:
            return self._visage_perdu(instant)

        if self.reference is None:
            if self.debut is None:
                self.debut = instant
            self.ouvertes.append((instant, ouverture))
            if inclinaison is not None:
                self.angles.append(inclinaison)
            if instant - self.debut < self.calibrage:
                return Etat("calibrage", 0.0, 0.0)
            if self.angles:
                self.reference_tete = float(np.median(self.angles))
            self._ajuster_reference()

        if inclinaison is not None:
            self.inclinaison = inclinaison - self.reference_tete
        yeux = ouverture / self.reference
        ferme = yeux < self._seuil() + (self.marge if self.ferme else 0)
        if self.inclinaison > self.inclinaison_max:
            ferme = ferme or self._tombe_endormi(instant)
        else:
            self.mesure_sure = instant
        self.ferme = ferme
        self._retenir(ouverture, instant)

        if self.precedent is not None:
            self.historique.append((instant, instant - self.precedent, self.ferme))
        self.precedent = instant
        while self.historique and instant - self.historique[0][0] > self.fenetre:
            self.historique.popleft()

        if not self.ferme or baille:
            self.ferme_depuis = None
        elif self.ferme_depuis is None:
            self.ferme_depuis = instant
        fermeture = 0.0 if self.ferme_depuis is None else instant - self.ferme_depuis

        perclos = self.perclos()
        recul = sum(duree for _, duree, _ in self.historique)
        if self._dort(fermeture, yeux):
            phase = "endormi"
        elif recul >= self.recul_min and perclos >= self.perclos_max:
            phase = "fatigué"
        else:
            phase = "éveillé"
        return Etat(phase, fermeture, perclos, yeux, self.inclinaison)

    def _seuil(self) -> float:
        """Baisse progressivement quand la tête descend de 20 à 35 degrés."""
        return float(np.interp(self.inclinaison, [20, 35], [self.ratio, self.ratio_tete_baissee]))

    def _dort(self, fermeture: float, yeux: float | None) -> bool:
        """Une fois lancée, l'alerte tient jusqu'à la réouverture des yeux."""
        doute = self.inclinaison > 20 and (yeux is None or yeux > self.nettement)
        attente = self.alerte_tete_baissee if doute else self.alerte
        self.endormi = fermeture > 0 and (self.endormi or fermeture >= attente)
        return self.endormi

    def _retenir(self, ouverture: float, instant: float) -> None:
        """Garde les mesures yeux ouverts et tête droite, et réajuste la référence."""
        if self.ferme or abs(self.inclinaison) > 15 or instant - self.ouvertes[-1][0] < 0.2:
            return
        self.ouvertes.append((instant, ouverture))
        while instant - self.ouvertes[0][0] > self.memoire:
            self.ouvertes.popleft()
        self._ajuster_reference()

    def _ajuster_reference(self) -> None:
        # Le 75e centile ignore les clignements.
        self.reference = float(np.percentile([o for _, o in self.ouvertes], 75))

    def _tombe_endormi(self, instant: float) -> bool:
        """Vrai si les yeux étaient déjà fermés quand la tête est descendue.

        Un clignement ne compte pas : on cligne souvent en baissant les yeux.
        """
        return (self.inclinaison > 10 and self.ferme_depuis is not None
                and self.mesure_sure - self.ferme_depuis >= 0.4
                and instant - self.mesure_sure <= self.absence_max)

    def _visage_perdu(self, instant: float) -> Etat:
        """Sans visage on ne conclut rien, sauf si la tête tombait, yeux déjà fermés."""
        self.precedent = None
        if self.reference is None:
            return Etat("calibrage", 0.0, 0.0)
        if not self._tombe_endormi(instant):
            self.ferme = self.endormi = False
            self.ferme_depuis = None
            return Etat("éveillé", 0.0, self.perclos())
        fermeture = instant - self.ferme_depuis
        phase = "endormi" if self._dort(fermeture, None) else "éveillé"
        return Etat(phase, fermeture, self.perclos(), None, self.inclinaison)

    def perclos(self) -> float:
        total = sum(duree for _, duree, _ in self.historique)
        fermes = sum(duree for _, duree, ferme in self.historique if ferme)
        return fermes / total if total else 0.0

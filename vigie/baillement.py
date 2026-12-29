"""Détection des bâillements, bouche visible ou cachée par la main."""

from collections import deque

import cv2
import mediapipe as mp
import numpy as np


class DetecteurBaillement:
    """Signale chaque bâillement une seule fois et compte les plus récents.

    Bouche visible : elle reste grande ouverte au moins une seconde. En parlant,
    elle ne s'ouvre que par petits coups.

    Main devant la bouche : MediaPipe place alors les lèvres comme si elles étaient
    fermées. On se sert donc de ce qui entoure ce moment. Soit la bouche commence à
    s'ouvrir puis « se ferme » d'un coup quand la main arrive, soit les yeux se
    plissent pendant que la main est là.
    """

    def __init__(self, ouverte=0.35, refermee=0.25, duree=1.0, debut=0.20, cachee=0.08,
                 plisses=0.75, duree_main=1.0, duree_yeux=0.8, delai=5.0, duree_max=8.0,
                 pause=2.0, memoire=300.0):
        self.ouverte = ouverte  # hauteur de la bouche divisée par sa largeur
        self.refermee = refermee
        self.duree = duree
        self.debut = debut  # ouverture qui annonce un bâillement avant la main
        self.cachee = cachee
        self.plisses = plisses  # yeux, par rapport à leur ouverture normale
        self.duree_main = duree_main
        self.duree_yeux = duree_yeux
        self.delai = delai  # temps laissé à la main après la disparition de la bouche
        self.duree_max = duree_max  # plus long, ce n'est plus un bâillement
        self.pause = pause  # calme nécessaire avant d'en compter un autre
        self.memoire = memoire
        self.recommencer()

    def recommencer(self):
        self.precedent: float | None = None
        self.ouverte_depuis: float | None = None
        self.dernieres: deque = deque()  # (instant, ouverture) de la dernière demi-seconde
        self.disparue: float | None = None  # instant où la bouche a disparu d'un coup
        self.temps_main = 0.0
        self.temps_yeux = 0.0
        self.debut_signal: float | None = None
        self.fin_signal = 0.0
        self.recents: deque = deque()  # instants des bâillements comptés

    @property
    def nombre(self) -> int:
        return len(self.recents)

    def en_cours(self, instant: float) -> bool:
        return self.debut_signal is not None and instant - self.debut_signal <= self.duree_max

    def ajouter(self, bouche: float | None, yeux: float | None, main: bool,
                instant: float) -> bool:
        """`yeux` vaut 1 pour l'ouverture normale. Renvoie True au moment du bâillement."""
        ecoule = 0.0 if self.precedent is None else min(instant - self.precedent, 0.2)
        self.precedent = instant
        while self.recents and instant - self.recents[0] > self.memoire:
            self.recents.popleft()

        visible = self._bouche_ouverte(bouche, instant)
        cache = self._bouche_cachee(bouche, yeux, main, instant, ecoule)
        if visible or cache or (main and self.debut_signal is not None):
            self.fin_signal = instant
        elif self.debut_signal is not None and instant - self.fin_signal > self.pause:
            self.debut_signal = None
        if (visible or cache) and self.debut_signal is None:
            self.debut_signal = instant
            self.recents.append(instant)
            return True
        return False

    def _bouche_ouverte(self, bouche, instant) -> bool:
        limite = self.ouverte if self.ouverte_depuis is None else self.refermee
        if bouche is None or bouche < limite:
            self.ouverte_depuis = None
            return False
        if self.ouverte_depuis is None:
            self.ouverte_depuis = instant
        return instant - self.ouverte_depuis >= self.duree

    def _bouche_cachee(self, bouche, yeux, main, instant, ecoule) -> bool:
        while self.dernieres and instant - self.dernieres[0][0] > 0.5:
            self.dernieres.popleft()
        invisible = bouche is None or bouche < self.cachee
        if invisible and any(b >= self.debut for _, b in self.dernieres):
            self.disparue = instant
            self.temps_main = 0.0
            self.dernieres.clear()
        if bouche is not None:
            self.dernieres.append((instant, bouche))

        if self.disparue is not None and instant - self.disparue > self.delai:
            self.disparue = None
        self.temps_main += ecoule * main
        plisses = main and yeux is not None and yeux < self.plisses
        self.temps_yeux = self.temps_yeux + ecoule if plisses else 0.0
        return main and (self.temps_yeux >= self.duree_yeux
                         or self.disparue is not None and self.temps_main >= self.duree_main)


class MainDevantBouche:
    """Cherche une main posée sur la bouche, dix fois par seconde au maximum."""

    def __init__(self, intervalle: float = 0.1):
        self.mains = mp.solutions.hands.Hands(max_num_hands=2, min_detection_confidence=0.5)
        self.intervalle = intervalle
        self.prochaine = 0.0
        self.resultat = False

    def detecter(self, image: np.ndarray, boite: np.ndarray, instant: float) -> bool:
        if instant < self.prochaine:
            return self.resultat
        self.prochaine = instant + self.intervalle
        x, y, largeur, hauteur = boite
        cote = max(largeur, hauteur)
        gauche, haut = int(max(x + largeur / 2 - cote, 0)), int(max(y + 0.65 * hauteur - cote, 0))
        droite, bas = int(x + largeur / 2 + cote), int(y + 0.65 * hauteur + cote)
        decoupe = image[haut:bas, gauche:droite]
        zoom = 320 / max(decoupe.shape[:2])
        decoupe = cv2.cvtColor(cv2.resize(decoupe, None, fx=zoom, fy=zoom), cv2.COLOR_BGR2RGB)
        trouvees = self.mains.process(decoupe).multi_hand_landmarks or []
        bouche = ((x + largeur / 2 - gauche) * zoom, (y + 0.8 * hauteur - haut) * zoom)
        tolerance = 0.15 * largeur * zoom
        self.resultat = any(
            cv2.pointPolygonTest(self._contour(main, decoupe), bouche, True) > -tolerance
            for main in trouvees)
        return self.resultat

    @staticmethod
    def _contour(main, image) -> np.ndarray:
        hauteur, largeur = image.shape[:2]
        points = np.float32([[p.x * largeur, p.y * hauteur] for p in main.landmark])
        return cv2.convexHull(points)

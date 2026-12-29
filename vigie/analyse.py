"""Assemble les modules : une image en entrée, une image annotée en sortie."""

import cv2
import numpy as np

from .ecran import BLANC, ORANGE, ROUGE, VERT, ecrire
from .emotions import ClassifieurEmotions, Lissage
from .identite import Annuaire
from .somnolence import DetecteurSomnolence, Etat, MesureYeux
from .visages import DetecteurVisages, Suivi

COULEURS = {"calibrage": BLANC, "éveillé": VERT, "fatigué": ORANGE, "endormi": ROUGE}


class Analyse:
    """La somnolence suit la personne la plus proche de la caméra."""

    def __init__(self, avec_identite: bool = True):
        self.detecteur = DetecteurVisages()
        self.suivi = Suivi()
        self.emotions = ClassifieurEmotions()
        self.yeux = MesureYeux()
        self.somnolence = DetecteurSomnolence()
        self.annuaire = Annuaire() if avec_identite else None
        self.principal: int | None = None

    def traiter(self, image: np.ndarray, instant: float) -> tuple[np.ndarray, Etat | None, list]:
        pistes = self.suivi.mettre_a_jour(self.detecteur.detecter(image))
        infos, textes = [], []
        sortie = image.copy()

        for piste in pistes:
            memoire = piste.memoire
            lissage = memoire.setdefault("lissage", Lissage())
            emotion, confiance = lissage.ajouter(
                self.emotions.probabilites(image, piste.visage), instant)
            if self.annuaire and self.annuaire.personnes and instant >= memoire.get("verif", 0):
                memoire["nom"], _ = self.annuaire.reconnaitre(
                    self.annuaire.empreinte(image, piste.visage))
                memoire["verif"] = instant + 1  # une vérification par seconde suffit
            nom = memoire.get("nom")
            infos.append({"piste": piste.numero, "nom": nom,
                          "emotion": emotion, "confiance": confiance})

            x, y, largeur, hauteur = piste.visage[:4].astype(int)
            cv2.rectangle(sortie, (x, y), (x + largeur, y + hauteur), VERT[::-1], 2)
            etiquette = f"{emotion} {confiance:.0%}"
            textes.append((f"{nom} : {etiquette}" if nom else etiquette,
                           max(x, 5), max(y - 30, 5), BLANC, 18))

        etat = self._vigilance(image, pistes, instant)
        if etat:
            message = f"{etat.phase}   yeux fermés {etat.perclos:.0%} du temps"
            textes.append((message, 10, image.shape[0] - 35, COULEURS[etat.phase], 18))
            if etat.phase == "endormi":
                textes.append(("RÉVEILLE-TOI !", 20, image.shape[0] - 100, ROUGE, 40))
                cv2.rectangle(sortie, (0, 0), (image.shape[1] - 1, image.shape[0] - 1),
                              ROUGE[::-1], 12)
        return (ecrire(sortie, textes) if textes else sortie), etat, infos

    def _vigilance(self, image, pistes, instant) -> Etat | None:
        if not pistes:
            return self.somnolence.ajouter(None, instant) if self.principal else None
        numeros = {p.numero: p for p in pistes}
        if self.principal not in numeros:
            if any(p.numero == self.principal for p in self.suivi.pistes):
                return self.somnolence.ajouter(None, instant)  # absence passagère
            principal = max(pistes, key=lambda p: p.visage[2] * p.visage[3])
            self.principal = principal.numero
            self.somnolence.recommencer()  # nouvelle personne, nouveau calibrage
        x, y, largeur, hauteur = numeros[self.principal].visage[:4]
        marge = 0.35 * max(largeur, hauteur)
        haut, gauche = int(max(y - marge, 0)), int(max(x - marge, 0))
        decoupe = image[haut:int(y + hauteur + marge), gauche:int(x + largeur + marge)]
        return self.somnolence.ajouter(self.yeux.mesurer(np.ascontiguousarray(decoupe)), instant)

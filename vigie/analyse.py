"""Assemble les modules : une image en entrée, une image annotée en sortie."""

import cv2
import numpy as np

from .ecran import BLANC, ORANGE, ROUGE, VERT, ecrire
from .emotions import ClassifieurEmotions, Lissage
from .identite import Annuaire
from .somnolence import DetecteurSomnolence, Etat, MesureVisage
from .visages import DetecteurVisages, Suivi

COULEURS = {"calibrage": BLANC, "éveillé": VERT, "fatigué": ORANGE, "endormi": ROUGE}


class Analyse:
    """La somnolence suit la personne la plus proche de la caméra."""

    def __init__(self, avec_identite: bool = True):
        self.detecteur = DetecteurVisages()
        self.suivi = Suivi()
        self.emotions = ClassifieurEmotions()
        self.mesure = MesureVisage()
        self.somnolence = DetecteurSomnolence()
        self.annuaire = Annuaire() if avec_identite else None
        self.principal: int | None = None
        self.derniere_boite: np.ndarray | None = None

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
            if etat.tete_baissee:
                message += "   tête baissée"
            textes.append((message, 10, image.shape[0] - 35, COULEURS[etat.phase], 18))
            if etat.phase == "endormi":
                textes.append(("ÉTAT DE SOMNOLENCE CONSTATÉ", 20, image.shape[0] - 90, ROUGE, 28))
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
            if self.somnolence.tete.baissee_depuis is None:
                self.somnolence.recommencer()  # nouvelle personne, nouveau calibrage
            elif not self._au_meme_endroit(principal):
                return self.somnolence.ajouter(None, instant)  # quelqu'un d'autre
            self.principal = principal.numero
        self.derniere_boite = numeros[self.principal].visage[:4].copy()
        x, y, largeur, hauteur = self.derniere_boite
        marge = 0.35 * max(largeur, hauteur)
        haut, gauche = int(max(y - marge, 0)), int(max(x - marge, 0))
        decoupe = image[haut:int(y + hauteur + marge), gauche:int(x + largeur + marge)]
        ouverture, inclinaison = self.mesure.mesurer(np.ascontiguousarray(decoupe))
        return self.somnolence.ajouter(ouverture, instant, inclinaison)

    def _au_meme_endroit(self, piste) -> bool:
        """Vrai si ce visage réapparaît là où la tête est tombée."""
        x, y, largeur, hauteur = self.derniere_boite
        distance = np.linalg.norm(piste.centre - [x + largeur / 2, y + hauteur / 2])
        return distance < 1.5 * max(largeur, hauteur)

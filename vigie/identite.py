"""Reconnaissance des personnes enregistrées (empreintes SFace)."""

from pathlib import Path

import cv2
import numpy as np

from .modeles import chemin

DOSSIER = Path(__file__).resolve().parent.parent / "visages"
SEUIL = 0.363  # seuil de similarité cosinus recommandé par OpenCV pour SFace


class Annuaire:
    """Compare un visage aux personnes enregistrées sur ce PC."""

    def __init__(self, dossier: Path = DOSSIER):
        self.dossier = Path(dossier)
        self.reseau = cv2.FaceRecognizerSF.create(chemin("identite"), "")
        self.personnes = {
            f.stem: np.load(f) for f in sorted(self.dossier.glob("*.npy"))
        }

    def empreinte(self, image: np.ndarray, visage: np.ndarray) -> np.ndarray:
        vecteur = self.reseau.feature(self.reseau.alignCrop(image, visage)).ravel().copy()
        return vecteur / np.linalg.norm(vecteur)

    def enregistrer(self, nom: str, empreintes: list[np.ndarray]) -> Path:
        self.dossier.mkdir(exist_ok=True)
        fichier = self.dossier / f"{nom}.npy"
        self.personnes[nom] = np.stack(empreintes)
        np.save(fichier, self.personnes[nom])
        return fichier

    def reconnaitre(self, empreinte: np.ndarray) -> tuple[str | None, float]:
        """Renvoie (nom, similarité), ou (None, similarité) si inconnu."""
        meilleur, score = None, -1.0
        for nom, connues in self.personnes.items():
            similarite = float(np.sort(connues @ empreinte)[-3:].mean())
            if similarite > score:
                meilleur, score = nom, similarite
        return (meilleur if score >= SEUIL else None), score

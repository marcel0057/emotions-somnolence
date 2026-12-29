"""Téléchargement des modèles, avec contrôle de leur empreinte SHA-256."""

import hashlib
import urllib.request
from pathlib import Path

DOSSIER = Path(__file__).resolve().parent.parent / "modeles"
BASE = "https://media.githubusercontent.com/media/opencv/opencv_zoo/main/models"

MODELES = {
    "detection": (
        "face_detection_yunet/face_detection_yunet_2023mar.onnx",
        "8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4",
    ),
    "emotion": (
        "facial_expression_recognition/"
        "facial_expression_recognition_mobilefacenet_2022july.onnx",
        "4f61307602fc089ce20488a31d4e4614e3c9753a7d6c41578c854858b183e1a9",
    ),
    "identite": (
        "face_recognition_sface/face_recognition_sface_2021dec.onnx",
        "0ba9fbfa01b5270c96627c4ef784da859931e02f04419c829e83484087c34e79",
    ),
}


def empreinte(fichier: Path) -> str:
    return hashlib.sha256(fichier.read_bytes()).hexdigest()


def afficher_avancement(blocs: int, taille_bloc: int, total: int) -> None:
    if total > 0:
        part = min(blocs * taille_bloc / total, 1)
        print(f"\r  {part:.0%} de {total / 1e6:.1f} Mo".replace("%", " %"), end="", flush=True)


def chemin(nom: str) -> str:
    """Renvoie le chemin du modèle, en le téléchargeant au premier appel."""
    relatif, attendue = MODELES[nom]
    fichier = DOSSIER / Path(relatif).name
    if fichier.exists() and empreinte(fichier) == attendue:
        return str(fichier)

    DOSSIER.mkdir(exist_ok=True)
    print(f"Téléchargement de {fichier.name}...")
    temporaire = fichier.with_suffix(".part")
    try:
        urllib.request.urlretrieve(f"{BASE}/{relatif}", temporaire, afficher_avancement)
    except KeyboardInterrupt:
        temporaire.unlink(missing_ok=True)
        raise SystemExit("\nTéléchargement arrêté. Relance le script pour recommencer.") from None
    print()
    if empreinte(temporaire) != attendue:
        temporaire.unlink()
        raise RuntimeError(f"{fichier.name} est incomplet ou modifié, relance le script.")
    temporaire.replace(fichier)
    return str(fichier)

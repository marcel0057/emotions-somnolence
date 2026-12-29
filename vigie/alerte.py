"""Messages vocaux : « État de somnolence constaté » et « Bâillement détecté »."""

import shutil
import subprocess
import sys
from pathlib import Path

SONS = Path(__file__).resolve().parent.parent / "sons"


def jouer(fichier: Path) -> None:
    """Lance le son sans attendre la fin, pour ne pas figer l'image."""
    if sys.platform == "win32":
        import winsound
        winsound.PlaySound(str(fichier), winsound.SND_FILENAME | winsound.SND_ASYNC)
        return
    lecteur = shutil.which("afplay") or shutil.which("aplay")
    if lecteur:
        subprocess.Popen([lecteur, str(fichier)], stdout=subprocess.DEVNULL,
                         stderr=subprocess.DEVNULL)
    else:
        print("\a", end="", flush=True)


class Alerte:
    """Annonce les messages à voix haute, sans qu'ils se chevauchent."""

    def __init__(self, intervalle: float = 5.0, lecture=jouer):
        self.intervalle = intervalle  # le plus long dure un peu plus de 3 secondes
        self.lecture = lecture
        self.prochaine = 0.0

    def dire(self, message: str, instant: float) -> None:
        """`message` est le nom d'un fichier du dossier sons, sans l'extension."""
        if instant >= self.prochaine:
            self.prochaine = instant + self.intervalle
            self.lecture(SONS / f"{message}.wav")

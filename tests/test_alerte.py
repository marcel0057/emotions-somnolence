import wave

import pytest

from vigie.alerte import SONS, Alerte


@pytest.mark.parametrize("message", ["somnolence", "baillement"])
def test_les_messages_ne_se_chevauchent_pas(message):
    with wave.open(str(SONS / f"{message}.wav")) as son:
        duree = son.getnframes() / son.getframerate()
    assert duree < Alerte().intervalle


def test_l_alerte_se_repete_toutes_les_cinq_secondes():
    lectures = []
    alerte = Alerte(lecture=lectures.append)
    for i in range(110):  # 11 secondes à 10 images par seconde
        alerte.dire("somnolence", i / 10)
    assert [fichier.name for fichier in lectures] == ["somnolence.wav"] * 3

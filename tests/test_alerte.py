import wave

from vigie.alerte import SON, Alerte


def test_le_message_ne_se_chevauche_pas():
    with wave.open(str(SON)) as son:
        duree = son.getnframes() / son.getframerate()
    assert duree < Alerte().intervalle


def test_l_alerte_se_repete_toutes_les_cinq_secondes():
    lectures = []
    alerte = Alerte(lecture=lambda: lectures.append(1))
    for i in range(110):  # 11 secondes à 10 images par seconde
        alerte.sonner(i / 10)
    assert len(lectures) == 3

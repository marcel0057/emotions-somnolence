import numpy as np

from vigie.visages import Suivi, recadrer


def test_suivi_garde_les_numeros():
    def visage(x):
        return np.array([x, 100, 80, 80] + [0] * 11, np.float32)
    suivi = Suivi()
    premiers = suivi.mettre_a_jour(np.stack([visage(100), visage(400)]))
    assert [p.numero for p in premiers] == [1, 2]
    # Même personnes, détectées dans l'ordre inverse et légèrement décalées.
    suivants = suivi.mettre_a_jour(np.stack([visage(410), visage(108)]))
    assert {p.numero: p.visage[0] for p in suivants} == {1: 108, 2: 410}


def test_recadrer_remet_les_yeux_a_l_horizontale():
    # Deux points blancs à la place des yeux, sur un visage penché de 45 degrés.
    image = np.zeros((300, 300, 3), np.uint8)
    for x, y in ((130, 130), (170, 170)):
        image[y - 4:y + 5, x - 4:x + 5] = 255
    visage = np.array([100, 100, 100, 100, 130, 130, 170, 170] + [0] * 7, np.float32)
    decoupe = recadrer(image, visage, 224)[:, :, 0]
    gauche, droite = decoupe[:, :112], decoupe[:, 112:]
    ligne_gauche = np.argwhere(gauche > 127)[:, 0].mean()
    ligne_droite = np.argwhere(droite > 127)[:, 0].mean()
    assert abs(ligne_gauche - ligne_droite) < 2

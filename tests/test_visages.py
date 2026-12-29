import numpy as np

from vigie.visages import Suivi


def test_suivi_garde_les_numeros():
    def visage(x):
        return np.array([x, 100, 80, 80] + [0] * 11, np.float32)
    suivi = Suivi()
    premiers = suivi.mettre_a_jour(np.stack([visage(100), visage(400)]))
    assert [p.numero for p in premiers] == [1, 2]
    # Même personnes, détectées dans l'ordre inverse et légèrement décalées.
    suivants = suivi.mettre_a_jour(np.stack([visage(410), visage(108)]))
    assert {p.numero: p.visage[0] for p in suivants} == {1: 108, 2: 410}

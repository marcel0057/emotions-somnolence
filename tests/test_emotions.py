import numpy as np
import pytest

from vigie.emotions import EMOTIONS, Lissage, softmax


def test_softmax():
    p = softmax(np.array([1000.0, 1000.0]))
    assert p == pytest.approx([0.5, 0.5])


def test_lissage_ignore_une_image_isolee():
    joie, peur = np.eye(7)[EMOTIONS.index("joie")], np.eye(7)[EMOTIONS.index("peur")]
    lissage = Lissage()
    for i in range(30):
        lissage.ajouter(joie, i / 30)
    lissage.ajouter(peur, 1.0)
    assert lissage.lire()[0] == "joie"
    for i in range(31, 90):
        lissage.ajouter(peur, i / 30)
    assert lissage.lire()[0] == "peur"


def test_sans_mesure_l_expression_est_incertaine():
    assert Lissage().lire() == ("incertain", 0.0)

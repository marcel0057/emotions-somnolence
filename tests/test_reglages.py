import pytest

from vigie.reglages import calculer


def test_seuils_a_mi_chemin():
    seuils, remarques = calculer({
        "normal": [0.30] * 20, "yeux_fermes": [0.18] * 20,
        "lecture": [0.24] * 20, "yeux_fermes_tete_baissee": [0.12] * 20})
    assert seuils == pytest.approx({"ratio": 0.70, "ratio_tete_baissee": 0.6})
    assert not remarques


def test_mesures_trop_proches():
    seuils, remarques = calculer({
        "normal": [0.30] * 20, "yeux_fermes": [0.06] * 20,
        "lecture": [0.13] * 20, "yeux_fermes_tete_baissee": [0.12] * 20})
    assert seuils == pytest.approx({"ratio": 0.6})
    assert len(remarques) == 1


def test_visage_jamais_vu():
    assert calculer({})[0] == {}

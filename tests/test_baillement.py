import pytest

from vigie.baillement import DetecteurBaillement
from vigie.somnolence import DetecteurSomnolence


def jouer(scenario, detecteur=None, cadence=25):
    """scenario = [(durée, bouche, yeux, main)] ; renvoie le nombre de bâillements."""
    detecteur = detecteur or DetecteurBaillement()
    instant = nombre = 0
    for duree, bouche, yeux, main in scenario:
        for _ in range(round(duree * cadence)):
            nombre += detecteur.ajouter(bouche, yeux, main, instant)
            instant += 1 / cadence
    return nombre


CALME = (3, 0.02, 1, False)


@pytest.mark.parametrize("cadence", [10, 25, 60])
def test_baillement_bouche_visible(cadence):
    assert jouer([CALME, (4, 0.8, 0.5, False), CALME], cadence=cadence) == 1


def test_parler_n_est_pas_bailler():
    assert jouer([CALME] + [(0.2, 0.4, 1, False), (0.15, 0.05, 1, False)] * 20) == 0


@pytest.mark.parametrize("cadence", [10, 25, 60])
def test_la_main_arrive_pendant_le_baillement(cadence):
    # Dès que la main couvre la bouche, MediaPipe la croit fermée.
    scenario = [CALME, (0.5, 0.4, 0.9, False), (3, 0.02, 0.9, True), CALME]
    assert jouer(scenario, cadence=cadence) == 1


def test_la_main_est_deja_devant_la_bouche():
    assert jouer([CALME, (1, 0.02, 1, True), (2, 0.02, 0.5, True), CALME]) == 1


def test_le_visage_n_est_plus_detecte_derriere_la_main():
    assert jouer([CALME, (0.5, 0.4, 0.9, False), (3, None, None, True), CALME]) == 1


def test_reflechir_la_main_sur_la_bouche():
    assert jouer([CALME, (15, 0.02, 1, True), CALME]) == 0


def test_deux_baillements_separes():
    baillement = (3, 0.7, 0.6, False)
    detecteur = DetecteurBaillement()
    assert jouer([CALME, baillement, CALME, baillement, CALME], detecteur) == 2
    assert detecteur.nombre == 2


def test_dormir_la_bouche_ouverte_reste_un_endormissement():
    baillement, somnolence = DetecteurBaillement(), DetecteurSomnolence()
    phases = []
    for i in range(20 * 25):
        instant = i / 25
        dort = instant > 4
        baillement.ajouter(0.6 if dort else 0.02, 0.2 if dort else 1, False, instant)
        etat = somnolence.ajouter(0.05 if dort else 0.3, instant, 0,
                                  baillement.en_cours(instant))
        phases.append(etat.phase)
    assert "endormi" not in phases[: 10 * 25]  # peut encore être un bâillement
    assert phases[-1] == "endormi"

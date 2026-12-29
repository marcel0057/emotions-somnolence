import numpy as np
import pytest

from vigie.somnolence import DetecteurSomnolence, inclinaison_tete, ouverture_oeil


def jouer(detecteur, scenario, cadence=30, instant=0.0):
    """scenario = [(durée, ouverture)] ; renvoie les états et l'instant final."""
    etats = []
    for duree, ouverture in scenario:
        for _ in range(round(duree * cadence)):
            etats.append(detecteur.ajouter(ouverture, instant))
            instant += 1 / cadence
    return etats, instant


def test_ouverture_oeil():
    ouvert = np.array([[0, 0], [1, 1], [2, 1], [3, 0], [2, -1], [1, -1]], float)
    ferme = ouvert * [1, 0.1]
    assert ouverture_oeil(ouvert) == pytest.approx(2 / 3)
    assert ouverture_oeil(ferme) < 0.1


@pytest.mark.parametrize("cadence", [10, 30, 60])
def test_un_clignement_ne_declenche_rien(cadence):
    etats, _ = jouer(DetecteurSomnolence(), [(4, 0.3), (0.3, 0.08), (3, 0.3)], cadence)
    assert {e.phase for e in etats} == {"calibrage", "éveillé"}


@pytest.mark.parametrize("cadence", [10, 30, 60])
def test_yeux_fermes_deux_secondes(cadence):
    detecteur = DetecteurSomnolence()
    etats, instant = jouer(detecteur, [(4, 0.3), (2, 0.08)], cadence)
    assert etats[-1].phase == "endormi"
    etats, _ = jouer(detecteur, [(0.5, 0.3)], cadence, instant)
    assert etats[-1].phase == "éveillé"


def test_le_seuil_s_adapte_a_la_personne():
    # Une personne aux yeux naturellement étroits n'est pas prise pour un dormeur.
    etats, _ = jouer(DetecteurSomnolence(), [(10, 0.17)])
    assert etats[-1].phase == "éveillé"


def test_cligner_pendant_le_calibrage():
    detecteur = DetecteurSomnolence()
    jouer(detecteur, [(1, 0.3), (0.4, 0.08), (2, 0.3)])
    assert detecteur.reference == pytest.approx(0.3)


def test_mesure_qui_tremble_autour_du_seuil():
    # Yeux fermés mesurés tantôt à 0,20, tantôt à 0,22 pour un seuil de 0,21.
    detecteur = DetecteurSomnolence()
    etats, _ = jouer(detecteur, [(4, 0.3)] + [(0.1, 0.20), (0.1, 0.22)] * 10)
    assert etats[-1].phase == "endormi"


def test_fatigue_par_fermetures_repetees():
    etats, _ = jouer(DetecteurSomnolence(), [(4, 0.3)] + [(1.5, 0.3), (0.8, 0.08)] * 15)
    assert etats[-1].phase == "fatigué"


def test_visage_perdu_ne_compte_pas_comme_ferme():
    detecteur = DetecteurSomnolence()
    etats, _ = jouer(detecteur, [(4, 0.3), (5, None), (1, 0.3)])
    assert "endormi" not in {e.phase for e in etats}


def incliner(detecteur, scenario, cadence=25, instant=0.0):
    """scenario = [(durée, angle)] ; un angle None veut dire que le visage a disparu."""
    etats = []
    for duree, angle in scenario:
        for _ in range(round(duree * cadence)):
            etats.append(detecteur.ajouter(None if angle is None else 0.3, instant, angle))
            instant += 1 / cadence
    return etats, instant


def test_inclinaison_de_la_tete():
    front, menton = np.array([0, 0, 0.0]), np.array([0, 100, 0.0])
    assert inclinaison_tete(front, menton) == pytest.approx(0)
    front[2] = -100  # le front avance vers la caméra
    assert inclinaison_tete(front, menton) == pytest.approx(45)


@pytest.mark.parametrize("cadence", [10, 25, 60])
def test_tete_baissee_deux_secondes(cadence):
    detecteur = DetecteurSomnolence()
    etats, instant = incliner(detecteur, [(4, 5), (2, 35)], cadence)
    assert etats[-1].phase == "endormi"
    etats, _ = incliner(detecteur, [(0.5, 5)], cadence, instant)
    assert etats[-1].phase == "éveillé"


def test_un_hochement_de_tete_ne_declenche_rien():
    etats, _ = incliner(DetecteurSomnolence(), [(4, 5)] + [(0.6, 35), (1, 5)] * 5)
    assert "endormi" not in {e.phase for e in etats}


def test_camera_placee_plus_bas_ou_plus_haut():
    # Seul l'écart avec la position de départ compte.
    etats, _ = incliner(DetecteurSomnolence(), [(10, 25)])
    assert etats[-1].phase == "éveillé"


def test_le_visage_disparait_quand_la_tete_tombe():
    etats, _ = incliner(DetecteurSomnolence(), [(4, 5), (0.2, 20), (0.2, 40), (3, None)])
    assert etats[-1].phase == "endormi"


def test_partir_la_tete_droite_ne_declenche_rien():
    etats, _ = incliner(DetecteurSomnolence(), [(4, 5), (5, None)])
    assert "endormi" not in {e.phase for e in etats}


def test_l_alerte_s_arrete_si_la_personne_ne_revient_pas():
    etats, _ = incliner(DetecteurSomnolence(), [(4, 5), (0.4, 40), (25, None)])
    assert etats[-1].phase == "éveillé"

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
    # Yeux fermés mesurés tantôt à 0,155, tantôt à 0,175 pour un seuil de 0,165.
    detecteur = DetecteurSomnolence()
    etats, _ = jouer(detecteur, [(4, 0.3)] + [(0.1, 0.155), (0.1, 0.175)] * 10)
    assert etats[-1].phase == "endormi"


def test_fatigue_par_fermetures_repetees():
    etats, _ = jouer(DetecteurSomnolence(), [(4, 0.3)] + [(1.5, 0.3), (0.8, 0.08)] * 15)
    assert etats[-1].phase == "fatigué"


def test_visage_perdu_ne_compte_pas_comme_ferme():
    detecteur = DetecteurSomnolence()
    etats, _ = jouer(detecteur, [(4, 0.3), (5, None), (1, 0.3)])
    assert "endormi" not in {e.phase for e in etats}


def incliner(detecteur, scenario, cadence=25, instant=0.0):
    """scenario = [(durée, angle, ouverture)] ; ouverture None : le visage a disparu."""
    etats = []
    for duree, angle, ouverture in scenario:
        for _ in range(round(duree * cadence)):
            etats.append(detecteur.ajouter(ouverture, instant, angle))
            instant += 1 / cadence
    return etats, instant


def test_inclinaison_de_la_tete():
    front, menton = np.array([0, 0, 0.0]), np.array([0, 100, 0.0])
    assert inclinaison_tete(front, menton) == pytest.approx(0)
    front[2] = -100  # le front avance vers la caméra
    assert inclinaison_tete(front, menton) == pytest.approx(45)


def test_baisser_la_tete_eveille_ne_declenche_rien():
    etats, _ = incliner(DetecteurSomnolence(), [(4, 5, 0.3), (20, 35, 0.25)])
    assert etats[-1].phase == "éveillé"


def test_regarder_son_clavier_ne_declenche_rien():
    # Quand le regard descend, les paupières se ferment à moitié.
    etats, _ = incliner(DetecteurSomnolence(), [(4, 5, 0.3), (10, 30, 0.19)])
    assert "endormi" not in {e.phase for e in etats}


def test_tete_penchee_en_permanence():
    etats, _ = incliner(DetecteurSomnolence(), [(4, 5, 0.3), (30, 17, 0.28)])
    assert {e.phase for e in etats} == {"calibrage", "éveillé"}


@pytest.mark.parametrize("cadence", [10, 25, 60])
def test_s_endormir_la_tete_baissee(cadence):
    detecteur = DetecteurSomnolence()
    etats, instant = incliner(detecteur, [(4, 5, 0.3), (3, 35, 0.05)], cadence)
    assert etats[-1].phase == "endormi"
    etats, _ = incliner(detecteur, [(0.5, 5, 0.3)], cadence, instant)
    assert etats[-1].phase == "éveillé"


def test_s_endormir_la_tete_un_peu_penchee():
    # Des yeux fermés mal mesurés (45 % de l'ouverture normale), tête à 15 degrés.
    etats, _ = incliner(DetecteurSomnolence(), [(4, 5, 0.3), (2, 20, 0.135)])
    assert etats[-1].phase == "endormi"


def test_fermer_les_yeux_apres_avoir_baisse_la_tete():
    etats, _ = incliner(DetecteurSomnolence(), [(4, 5, 0.3), (2, 45, 0.25), (3, 45, 0.11)])
    assert etats[-1].phase == "endormi"


def test_le_visage_disparait_quand_la_tete_tombe():
    # À 40 degrés l'œil déformé paraît rouvert, puis le visage n'est plus détecté.
    chute = [(4, 5, 0.3), (0.5, 8, 0.05), (0.2, 20, 0.05), (0.2, 45, 0.2)]
    etats, _ = incliner(DetecteurSomnolence(), chute + [(3, None, None)])
    assert etats[-1].phase == "endormi"


def test_cligner_en_baissant_la_tete():
    etats, _ = incliner(DetecteurSomnolence(), [(4, 5, 0.3), (0.2, 20, 0.05), (10, 45, 0.2)])
    assert "endormi" not in {e.phase for e in etats}


def test_se_pencher_hors_du_champ_eveille():
    etats, _ = incliner(DetecteurSomnolence(), [(4, 5, 0.3), (0.4, 40, 0.28), (5, None, None)])
    assert "endormi" not in {e.phase for e in etats}


def test_l_alerte_s_arrete_si_la_personne_ne_revient_pas():
    etats, _ = incliner(DetecteurSomnolence(), [(4, 5, 0.3), (0.6, 30, 0.05), (25, None, None)])
    assert etats[-1].phase == "éveillé"


def test_la_reference_se_corrige_apres_un_mauvais_calibrage():
    # Yeux à moitié ouverts pendant le calibrage, puis normaux.
    detecteur = DetecteurSomnolence()
    jouer(detecteur, [(4, 0.15), (30, 0.3)])
    assert detecteur.reference == pytest.approx(0.3)

import hashlib

import pytest

from vigie import modeles


@pytest.fixture
def faux_modele(monkeypatch, tmp_path):
    contenu = b"x" * 1000
    monkeypatch.setattr(modeles, "DOSSIER", tmp_path)
    monkeypatch.setitem(modeles.MODELES, "essai",
                        ("essai/essai.onnx", hashlib.sha256(contenu).hexdigest()))
    return contenu


def test_l_avancement_s_affiche(faux_modele, monkeypatch, capsys, tmp_path):
    def telecharger(_, fichier, suivi=None):
        for bloc in range(3):
            if suivi:
                suivi(bloc, 500, 1000)
        fichier.write_bytes(faux_modele)

    monkeypatch.setattr(modeles.urllib.request, "urlretrieve", telecharger)
    assert modeles.chemin("essai") == str(tmp_path / "essai.onnx")
    sortie = capsys.readouterr().out
    assert "50 %" in sortie and "100 %" in sortie


def test_ctrl_c_arrete_proprement(faux_modele, monkeypatch, tmp_path):
    def interrompre(_, fichier, suivi=None):
        fichier.write_bytes(b"debut")
        raise KeyboardInterrupt

    monkeypatch.setattr(modeles.urllib.request, "urlretrieve", interrompre)
    with pytest.raises(SystemExit, match="Relance"):
        modeles.chemin("essai")
    assert not list(tmp_path.iterdir())

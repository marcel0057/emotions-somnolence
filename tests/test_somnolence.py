import numpy as np
import pytest

from vigie.somnolence import ouverture_oeil


def test_ouverture_oeil():
    ouvert = np.array([[0, 0], [1, 1], [2, 1], [3, 0], [2, -1], [1, -1]], float)
    ferme = ouvert * [1, 0.1]
    assert ouverture_oeil(ouvert) == pytest.approx(2 / 3)
    assert ouverture_oeil(ferme) < 0.1

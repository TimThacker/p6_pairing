"""Slow tests that need pandapower (IEEE 118)."""
import numpy as np
import pytest

pytest.importorskip("pandapower")


@pytest.fixture(scope="module")
def emodel():
    from p6bound.linear.energy import EModel
    return EModel(1.0)


def test_energy_model_is_symmetric_positive_definite(emodel):
    A = emodel.A
    assert np.allclose(A, A.T)
    assert np.linalg.eigvalsh(A)[0] > 0.19


def test_energy_pair_formula(emodel):
    for O in ([3, 7], [44, 60], [100]):
        assert np.allclose(emodel.dz(O), emodel.dz_direct(O), atol=1e-12)

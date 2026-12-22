"""Module contains tests for the methods shared by the finite volume methods."""

import warnings

import numpy as np
import porepy as pp
import pytest

import pygeon as pg


@pytest.fixture(params=[pg.TPFA, pg.TPSA])
def discr(request: pytest.FixtureRequest) -> pg.FiniteVolumeDiscretization:
    return request.param("test")


def test_div(discr, unit_sd_3d):
    # The i-th dual variable is the flux of i * (x, y, z), with divergence 3 * i
    factors = np.arange(1, discr.ndof_per_element(3) + 1)
    flux = np.sum(unit_sd_3d.face_centers * unit_sd_3d.face_normals, axis=0)

    div = discr.div(unit_sd_3d) @ np.kron(factors, flux)

    np.testing.assert_allclose(div, np.kron(3 * factors, unit_sd_3d.cell_volumes))


def test_face_area_scaling(discr, unit_sd_3d):
    # The face areas are the lengths of the normals, repeated for each dual variable
    areas = np.linalg.norm(unit_sd_3d.face_normals, axis=0)
    known = np.kron(np.ones(discr.ndof_per_element(3)), areas)

    np.testing.assert_allclose(discr.face_area_scaling(unit_sd_3d), known)


def test_check_nonnegative_weights(discr):
    with pytest.warns(UserWarning, match="There are 2 extra-cellular cell centers"):
        discr.check_nonnegative_weights(np.array([1.0, -1.0, 0.0, -2.0]))

    # No warning if all the weights are nonnegative
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        discr.check_nonnegative_weights(np.array([1.0, 0.0]))


def test_compute_harmonic_avg():
    # Face 0 is shared by two cells, face 1 is adjacent to one. TPSA has its own version
    faces = np.array([0, 1, 0])
    dists = np.array([1.0, 2.0, 3.0])

    avg = pg.TPFA("test").compute_harmonic_avg(faces, dists)

    np.testing.assert_allclose(avg, [1 / 4, 1 / 2])


def test_get_bcs_from_data(discr, unit_sd_3d):
    # The boundary conditions are created and stored in the data the first time, and
    # then retrieved from it
    data = pp.initialize_data({}, discr.keyword)
    bcs = discr.get_bcs_from_data(unit_sd_3d, data)

    assert isinstance(bcs, discr.bc_type)
    assert discr.get_bcs_from_data(unit_sd_3d, data) is bcs

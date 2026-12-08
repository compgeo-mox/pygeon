"""Module contains general tests for polynomials projection."""

import numpy as np
import pytest
import scipy.sparse as sps

import pygeon as pg


@pytest.fixture(
    params=[
        pg.Lagrange1,
        pg.Lagrange2,
        pg.RT0,
        pg.BDM1,
        pg.RT1,
        pg.PwConstants,
        pg.PwLinears,
        pg.PwQuadratics,
    ]
)
def discr(request: pytest.FixtureRequest) -> pg.Discretization:
    return request.param("test")


def test_mass_matrix(discr, unit_sd):
    # Test if the mass matrix corresponds to the matrix obtained by first mapping to the
    # piecewise polynomials.
    poly_order = discr.poly_order
    tensor_order = discr.tensor_order

    mass = discr.assemble_mass_matrix(unit_sd)
    pi = pg.proj_to_PwPolynomials(discr, unit_sd, poly_order)

    poly = pg.get_PwPolynomials(poly_order, tensor_order)()
    poly_mass = poly.assemble_mass_matrix(unit_sd)

    diff = pi.T @ poly_mass @ pi - mass

    assert np.allclose(diff.data, 0)


def test_lumped_matrix(discr, unit_sd):
    # Test if the lumped mass matrix corresponds to the matrix obtained by first mapping
    # to the piecewise polynomials.
    if isinstance(discr, pg.RT0):
        pytest.skip(
            "The RT0 lumped matrix does not coincide with the one from the piecewise "
            "polynomial interpolation"
        )

    poly_order = discr.poly_order
    tensor_order = discr.tensor_order

    lumped = discr.assemble_lumped_matrix(unit_sd)
    pi = pg.proj_to_PwPolynomials(discr, unit_sd, poly_order)

    poly = pg.get_PwPolynomials(poly_order, tensor_order)()
    poly_lumped = poly.assemble_lumped_matrix(unit_sd)

    diff = pi.T @ poly_lumped @ pi - lumped

    assert np.allclose(diff.data, 0)


@pytest.mark.parametrize("tensor_order", [0, 1, 2])
def test_up_and_down_projection(tensor_order, unit_sd):
    discr_0 = pg.get_PwPolynomials(0, tensor_order)("test")
    discr_1 = pg.get_PwPolynomials(1, tensor_order)("test")

    Pi_up = pg.proj_to_PwPolynomials(discr_0, unit_sd, 1)
    Pi_down = pg.proj_to_PwPolynomials(discr_1, unit_sd, 0)

    Identity = Pi_down @ Pi_up
    I_known = sps.eye_array(Identity.shape[0])

    assert np.allclose((Identity - I_known).data, 0)


def test_faulty_input_pwp():
    with pytest.raises(NotImplementedError):
        pg.get_PwPolynomials(-1, 0)


def test_unsupported_order():
    with pytest.raises(NotImplementedError, match="Unsupported polynomial order 2"):
        pg.get_PwMonomials(2, pg.SCALAR)

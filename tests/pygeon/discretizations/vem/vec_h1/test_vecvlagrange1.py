"""Module contains specific tests for the vector virtual Lagrangean L1
discretization."""

import numpy as np
import porepy as pp
import pytest

import pygeon as pg
from tests.helpers import matrix_equals


@pytest.fixture
def discr():
    return pg.VecVLagrange1("test")


def test_ndof(discr, pentagon_sd):
    assert discr.ndof(pentagon_sd) == 10


def test_compliance_lagrange1_triangles(discr, unit_sd_2d):
    lag1 = pg.VecLagrange1(discr.keyword)

    lag_mass = lag1.assemble_mass_matrix(unit_sd_2d)
    vlag_mass = discr.assemble_mass_matrix(unit_sd_2d)

    lag_stiff = lag1.assemble_stiff_matrix_elasticity(unit_sd_2d)
    vlag_stiff = discr.assemble_stiff_matrix_elasticity(unit_sd_2d)

    assert np.allclose((lag_mass - vlag_mass).data, 0)
    assert np.allclose((lag_stiff - vlag_stiff).data, 0)


def test_zero_stabilization_on_triangles(discr, unit_sd_2d):
    S = discr.assemble_stabilization(unit_sd_2d, np.ones(unit_sd_2d.num_cells))
    assert np.allclose(S.data, 0)


def test_assemble_mass(discr, ref_square):
    M = discr.assemble_mass_matrix(ref_square)

    M_known = (
        np.array(
            [
                [119, -63, -63, 91, 0, 0, 0, 0],
                [-63, 119, 91, -63, 0, 0, 0, 0],
                [-63, 91, 119, -63, 0, 0, 0, 0],
                [91, -63, -63, 119, 0, 0, 0, 0],
                [0, 0, 0, 0, 119, -63, -63, 91],
                [0, 0, 0, 0, -63, 119, 91, -63],
                [0, 0, 0, 0, -63, 91, 119, -63],
                [0, 0, 0, 0, 91, -63, -63, 119],
            ]
        )
        / 336
    )

    assert matrix_equals(M.todense(), M_known)


def test_assemble_div(discr, ref_square):
    div = discr.assemble_div_matrix(ref_square)
    div_known = np.array([[-1, 1, -1, 1, -1, -1, 1, 1]]) / 2

    assert matrix_equals(div.todense(), div_known)


def test_assemble_symgrad(discr, ref_square):
    symgrad = discr.assemble_symgrad_matrix(ref_square)
    symgrad_known = (
        np.array(
            [
                [-2, 2, -2, 2, 0, 0, 0, 0],
                [-1, -1, 1, 1, -1, 1, -1, 1],
                [-1, -1, 1, 1, -1, 1, -1, 1],
                [0, 0, 0, 0, -2, -2, 2, 2],
            ]
        )
        / 4
    )

    assert matrix_equals(symgrad.todense(), symgrad_known)


def test_assemble_divdiv(discr, ref_square):
    # With mu = 0, both the symgrad term and the stabilization vanish
    data = pp.initialize_data({}, discr.keyword, {pg.LAME_MU: 0, pg.LAME_LAMBDA: 1})
    divdiv = discr.assemble_stiff_matrix_elasticity(ref_square, data)
    divdiv_known = (
        np.array(
            [
                [1, -1, 1, -1, 1, 1, -1, -1],
                [-1, 1, -1, 1, -1, -1, 1, 1],
                [1, -1, 1, -1, 1, 1, -1, -1],
                [-1, 1, -1, 1, -1, -1, 1, 1],
                [1, -1, 1, -1, 1, 1, -1, -1],
                [1, -1, 1, -1, 1, 1, -1, -1],
                [-1, 1, -1, 1, -1, -1, 1, 1],
                [-1, 1, -1, 1, -1, -1, 1, 1],
            ]
        )
        / 4
    )

    assert matrix_equals(divdiv.todense(), divdiv_known)


def test_assemble_symgradsymgrad(discr, ref_square):
    # With lambda = 0, only the symgrad term and the stabilization, scaled with 2 mu,
    # remain
    mu = 0.5
    data = pp.initialize_data({}, discr.keyword, {pg.LAME_MU: mu, pg.LAME_LAMBDA: 0})
    stab = discr.assemble_stabilization(ref_square, 2 * mu * np.ones(1))
    symgradsymgrad = discr.assemble_stiff_matrix_elasticity(ref_square, data) - stab
    symgradsymgrad_known = (
        np.array(
            [
                [3, -1, 1, -3, 1, -1, 1, -1],
                [-1, 3, -3, 1, 1, -1, 1, -1],
                [1, -3, 3, -1, -1, 1, -1, 1],
                [-3, 1, -1, 3, -1, 1, -1, 1],
                [1, 1, -1, -1, 3, 1, -1, -3],
                [-1, -1, 1, 1, 1, 3, -3, -1],
                [1, 1, -1, -1, -1, -3, 3, 1],
                [-1, -1, 1, 1, -3, -1, 1, 3],
            ]
        )
        / 8
    )

    assert matrix_equals(symgradsymgrad.todense(), symgradsymgrad_known)


def test_interp_and_eval(discr, ref_octagon):
    func = lambda x: x
    interp_func = discr.interpolate(ref_octagon, func)
    eval_interp = discr.eval_at_cell_centers(ref_octagon) @ interp_func

    known_vals = np.vstack([func(c) for c in ref_octagon.cell_centers.T]).T.ravel()

    assert np.allclose(eval_interp, known_vals)


def test_range_discr_class(discr):
    with pytest.raises(NotImplementedError):
        discr.get_range_discr_class(3)

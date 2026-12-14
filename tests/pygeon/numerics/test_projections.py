"""Module contains tests to validate the projections."""

import numpy as np
import pytest

import pygeon as pg


def test_eval_lagrange1(unit_sd: pg.Grid):
    mdg = pg.as_mdg(unit_sd)

    discr = pg.Lagrange1("test")
    P = pg.eval_at_cell_centers(mdg, discr)

    assert np.allclose(P.data, 1 / (unit_sd.dim + 1))


def test_eval_at_cc_pwconstants(mdg: pg.MixedDimensionalGrid):
    discr = pg.PwConstants("test")
    P = pg.eval_at_cell_centers(mdg, discr)

    known = np.hstack([1 / sd.cell_volumes for sd in mdg.subdomains()])

    assert np.allclose(P.data, known)


@pytest.mark.parametrize("discr_class", [pg.RT0, pg.VecLagrange1])
def test_eval_with_empty_blocks(discr_class, mdg):
    # The spaces without dofs on the intersection points of the fractures give empty
    # blocks there, with a row for each component at the cell of the point
    discr = discr_class("test")
    P = pg.eval_at_cell_centers(mdg, discr)

    num_cells = sum(sd.num_cells for sd in mdg.subdomains())
    ndof = sum(discr.ndof(sd) for sd in mdg.subdomains())
    known_shape = (pg.AMBIENT_DIM**discr.tensor_order * num_cells, ndof)
    assert P.shape == known_shape, f"Shape {P.shape} instead of {known_shape}"

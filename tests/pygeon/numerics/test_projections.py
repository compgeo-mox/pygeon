"""Module contains tests to validate the projections."""

import numpy as np
import pytest

import pygeon as pg


def test_eval_lagrange1(unit_sd: pg.Grid):
    mdg = pg.as_mdg(unit_sd)

    discr = pg.Lagrange1("test")
    P = pg.eval_at_cell_centers(mdg, discr)

    assert np.allclose(P.data, 1 / (unit_sd.dim + 1))


@pytest.mark.parametrize("discr_class", [pg.PwLinears, pg.PwQuadratics])
def test_eval_at_cc_of_one(discr_class, mdg):
    # The function equal to one has all the dofs equal to one, also on the intersection
    # points of the fractures
    P = pg.eval_at_cell_centers(mdg, discr_class("test"))
    values = P @ np.ones(P.shape[1])

    known = np.ones(mdg.num_subdomain_cells())
    assert np.allclose(values, known), f"Values {values} instead of one"


def test_eval_at_cc_pwconstants(mdg: pg.MixedDimensionalGrid):
    discr = pg.PwConstants("test")
    P = pg.eval_at_cell_centers(mdg, discr)

    known = np.hstack([1 / sd.cell_volumes for sd in mdg.subdomains()])

    assert np.allclose(P.data, known)


@pytest.mark.parametrize("discr_class", [pg.Lagrange1, pg.RT0, pg.VecLagrange1])
def test_eval_with_empty_blocks(discr_class, mdg):
    # These spaces have no dofs on the intersection points of the fractures. The
    # evaluation there must give a block with no columns and a row for each component,
    # without dividing by the number of nodes of the cell, which is zero: errstate turns
    # the division into an error
    discr = discr_class("test")
    with np.errstate(divide="raise"):
        P = pg.eval_at_cell_centers(mdg, discr)

    ndof = sum(discr.ndof(sd) for sd in mdg.subdomains())
    num_rows = pg.AMBIENT_DIM**discr.tensor_order * mdg.num_subdomain_cells()
    known_shape = (num_rows, ndof)
    assert P.shape == known_shape, f"Shape {P.shape} instead of {known_shape}"

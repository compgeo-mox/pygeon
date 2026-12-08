"""Module contains the consistency tests of the dimensions of the discretizations."""

import numpy as np
import pytest

import pygeon as pg


def check_methods_on_grid(discr: pg.Discretization, sd: pg.Grid) -> None:
    """
    Check that the dofs, the mass and differential matrices, the interpolation and the
    evaluation at the cell centers are defined on the grid, with consistent shapes.
    """
    ndof = discr.ndof(sd)

    mass = discr.assemble_mass_matrix(sd)
    assert mass.shape == (ndof, ndof), f"mass {mass.shape}, ndof {ndof}"

    diff = discr.assemble_diff_matrix(sd)
    assert diff.shape[1] == ndof, f"diff {diff.shape}, ndof {ndof}"

    value_shape = (pg.AMBIENT_DIM,) * discr.tensor_order
    func = lambda x: np.ones(value_shape + (x.shape[1],))
    interp = discr.interpolate(sd, func)
    assert interp.shape == (ndof,), f"interpolant {interp.shape}, ndof {ndof}"

    # VBDM1 does not implement the evaluation at the cell centers, in any dimension
    if not isinstance(discr, pg.VBDM1):
        eval_cc = discr.eval_at_cell_centers(sd)
        assert eval_cc.shape[1] == ndof, f"evaluation {eval_cc.shape}, ndof {ndof}"


def test_methods_on_dims(discr, unit_sd):
    check_methods_on_grid(discr, unit_sd)


def test_methods_on_point_grid(discr_class, ref_sd_0d):
    if 0 not in discr_class.dims:
        pytest.skip(f"{discr_class.__name__} is not defined in 0D")
    check_methods_on_grid(discr_class("test"), ref_sd_0d)

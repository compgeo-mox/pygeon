"""Module contains the tests of the shapes of the matrices on the defined dimensions."""

import numpy as np
import pytest

import pygeon as pg

methods_on_dim = [
    "assemble_mass_matrix",
    "assemble_diff_matrix",
    "interpolate",
    "eval_at_cell_centers",
]


def check_method_on_grid(discr: pg.Discretization, sd: pg.Grid, method: str) -> None:
    """
    Check that the method is defined on the grid, with a shape consistent with the dofs.
    """
    if isinstance(discr, pg.VBDM1) and method == "eval_at_cell_centers":
        pytest.skip("VBDM1 does not implement the evaluation at the cell centers")

    ndof = discr.ndof(sd)
    match method:
        case "assemble_mass_matrix":
            mass = discr.assemble_mass_matrix(sd)
            assert mass.shape == (ndof, ndof), f"mass {mass.shape}, ndof {ndof}"
        case "assemble_diff_matrix":
            diff = discr.assemble_diff_matrix(sd)
            assert diff.shape[1] == ndof, f"diff {diff.shape}, ndof {ndof}"
        case "interpolate":
            value_shape = (pg.AMBIENT_DIM,) * discr.tensor_order
            func = lambda x: np.ones(value_shape + (x.shape[1],))
            interp = discr.interpolate(sd, func)
            assert interp.shape == (ndof,), f"interpolant {interp.shape}, ndof {ndof}"
        case "eval_at_cell_centers":
            eval_cc = discr.eval_at_cell_centers(sd)
            assert eval_cc.shape[1] == ndof, f"evaluation {eval_cc.shape}, ndof {ndof}"


@pytest.mark.parametrize("method", methods_on_dim)
def test_methods_on_dims(discr, unit_sd, method):
    check_method_on_grid(discr, unit_sd, method)


@pytest.mark.parametrize("method", methods_on_dim)
def test_methods_on_point_grid(discr_class, ref_sd_0d, method):
    if not discr_class.defined_on_dim[0]:
        pytest.skip(f"{discr_class.__name__} is not defined in 0D")
    check_method_on_grid(discr_class("test"), ref_sd_0d, method)

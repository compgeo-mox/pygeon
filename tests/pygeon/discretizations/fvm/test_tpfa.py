"""Unit tests for the TPFA finite-volume discretization."""

import pytest

import pygeon as pg


@pytest.fixture
def discr() -> pg.TPFA:
    """Create a TPFA discretization with a test keyword."""
    return pg.TPFA("test")


def check_methods_on_grid(discr: pg.TPFA, sd: pg.Grid) -> None:
    """Check that the system matrix and the interpolation are defined on the grid."""
    ndof = discr.ndof(sd)
    assert ndof == sd.num_cells, f"ndof {ndof}, cells {sd.num_cells}"

    system = discr.assemble_system_matrix(sd, None)
    assert system.shape == (ndof, ndof), f"system {system.shape}, ndof {ndof}"

    interp = discr.interpolate(sd, lambda x: x[0])
    assert interp.shape == (ndof,), f"interpolant {interp.shape}, ndof {ndof}"


def test_methods_on_dims(discr, unit_sd):
    assert discr.defined_on_dim[unit_sd.dim], f"TPFA not defined in {unit_sd.dim}D"
    check_methods_on_grid(discr, unit_sd)


def test_methods_on_point_grid(discr, ref_sd_0d):
    assert discr.defined_on_dim[0], "TPFA not defined in 0D"
    check_methods_on_grid(discr, ref_sd_0d)

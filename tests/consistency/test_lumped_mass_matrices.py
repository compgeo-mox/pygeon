"""Module contains the consistency tests of the lumped mass matrices."""

import numpy as np
import pytest

import pygeon as pg


def test_lumped_consistency(discr, unit_sd, no_lumped):
    # The lumped and the full mass matrix give the same product of a constant with each
    # basis function, and so with any function of the space, e.g. a linear one
    if isinstance(discr, no_lumped):
        pytest.skip(f"{type(discr).__name__} has no lumped matrix")
    if isinstance(discr, (pg.RT0, pg.VecRT0, pg.VecVRT0, pg.NedelecR0)):
        pytest.skip("The lumped matrix of the lowest order is not consistent")

    lumped = discr.assemble_lumped_matrix(unit_sd)
    mass = discr.assemble_mass_matrix(unit_sd)

    value_shape = (pg.AMBIENT_DIM,) * discr.tensor_order
    ones = discr.interpolate(unit_sd, lambda x: np.ones(value_shape + (x.shape[1],)))

    assert np.allclose(lumped @ ones, mass @ ones)

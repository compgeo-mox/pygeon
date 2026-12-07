"""Tests for finite-volume boundary condition objects."""

import numpy as np
import porepy as pp
import pytest

import pygeon as pg


def test_double_bdry_condition(unit_sd_3d):
    """Check that setting both primary and dual BCs emits a warning."""
    data = pp.initialize_data({}, pg.UNITARY_DATA)
    bcs = pg.FlowBC(unit_sd_3d, data)

    bdry_faces = unit_sd_3d.tags["domain_boundary_faces"]
    bcs.set_flux_bcs(bdry_faces, np.ones(unit_sd_3d.num_faces))

    with pytest.warns():
        bcs.set_pressure_bcs(bdry_faces, np.ones(unit_sd_3d.num_faces))


def test_wrong_shape_of_boundary_values(unit_sd_3d):
    """Check that boundary values of the wrong shape raise an error."""
    data = pp.initialize_data({}, pg.UNITARY_DATA)
    bcs = pg.ElasticityBC(unit_sd_3d, data)

    # One value per face, instead of one per component and face
    u_0 = np.zeros(unit_sd_3d.num_faces)
    with pytest.raises(ValueError, match="Boundary values must be of shape"):
        bcs.set_displacement_bcs(u_0=u_0)

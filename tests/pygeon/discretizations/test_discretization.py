"""Module contains general tests for all discretizations."""

import numpy as np
import porepy as pp
import pytest

import pygeon as pg


def test_string_repr():
    discr = pg.PwConstants("test")
    repr = str(discr)
    known = "Discretization of type PwConstants with keyword test"

    assert repr == known


# Coverage test
def test_unvectorized_interpolation(unit_sd_2d):
    discr = pg.Lagrange1()
    func = lambda _: np.arange(15)

    with pytest.raises(RuntimeError):
        discr.interpolate(unit_sd_2d, func)


def test_constant_interpolation_at_three_points():
    # On a triangle, RT0 evaluates the function at 3 face centers and Lagrange1 at 3
    # nodes, as many as the components of a vector: a constant vector is repeated at
    # each point, and the values of a scalar function at the 3 points are kept
    sd = pg.reference_element(2)
    sd.compute_geometry()
    rt0 = pg.RT0()
    vec = np.array([1.0, 2.0, 0.0])

    constant = rt0.interpolate(sd, lambda _: vec)
    vectorized = rt0.interpolate(
        sd, lambda x: np.tile(vec.reshape((-1, 1)), x.shape[1])
    )
    assert np.allclose(constant, vectorized)

    p1 = pg.Lagrange1()
    assert np.allclose(p1.interpolate(sd, lambda x: x[0]), sd.nodes[0])


@pytest.mark.parametrize(
    "discr_class, dim, known",
    [
        (pg.Lagrange1, 1, [1, 0, 0, 0]),
        (pg.Lagrange1, 3, [1, 0, 0, 0]),
        (pg.Lagrange2, 2, [1, 1, 0, 0]),
        (pg.NedelecR0, 3, [0, 1, 0, 0]),
        (pg.NedelecF1, 3, [0, 2, 0, 0]),
        (pg.RT0, 1, [1, 0, 0, 0]),
        (pg.RT0, 2, [0, 1, 0, 0]),
        (pg.RT0, 3, [0, 0, 1, 0]),
        (pg.BDM1, 2, [0, 2, 0, 0]),
        (pg.BDM1, 3, [0, 0, 3, 0]),
        (pg.RT1, 2, [0, 2, 2, 0]),
        (pg.RT1, 3, [0, 0, 3, 3]),
        (pg.PwConstants, 2, [0, 0, 1, 0]),
        (pg.PwConstants, 3, [0, 0, 0, 1]),
        (pg.PwLinears, 2, [0, 0, 3, 0]),
        (pg.PwQuadratics, 3, [0, 0, 0, 10]),
        (pg.VecLagrange1, 3, [3, 0, 0, 0]),
        (pg.VecRT0, 2, [0, 2, 0, 0]),
        (pg.SymMatPwConstants, 2, [0, 0, 3, 0]),
        (pg.TPFA, 2, [0, 0, 1, 0]),
        (pg.TPSA, 2, [0, 0, 4, 0]),
    ],
)
def test_ndof_per_entity(discr_class, dim, known):
    assert np.array_equal(discr_class("test").ndof_per_entity(dim), known)


@pytest.mark.parametrize(
    "discr_class",
    [
        pg.Lagrange1,
        pg.Lagrange2,
        pg.NedelecR0,
        pg.NedelecF1,
        pg.RT0,
        pg.BDM1,
        pg.RT1,
        pg.PwConstants,
        pg.PwLinears,
        pg.PwQuadratics,
        pg.VecLagrange1,
        pg.VecRT0,
        pg.SymMatPwLinears,
        pg.TPFA,
        pg.TPSA,
    ],
)
def test_ndof_per_element_on_reference_element(discr_class, ref_sd):
    discr = discr_class("test")
    dofs = discr.ndof_per_entity(ref_sd.dim)

    assert dofs.size == 4
    assert np.all(dofs >= 0)
    # a single element carries all the degrees of freedom of the grid
    assert discr.ndof_per_element(ref_sd.dim) == discr.ndof(ref_sd)


def test_ndof_per_entity_of_point_grid(ref_sd_0d):
    # a point grid consists of a single cell, on which the piecewise constants
    # place their only degree of freedom
    p0 = pg.PwConstants("test")
    assert np.array_equal(p0.ndof_per_entity(0), [1, 0, 0, 0])
    assert p0.ndof_per_element(0) == 1
    assert p0.ndof(ref_sd_0d) == 1

    # such a grid has neither nodes nor faces, so the other spaces have no dofs
    assert pg.Lagrange1("test").ndof(ref_sd_0d) == 0
    assert pg.RT0("test").ndof(ref_sd_0d) == 0


def test_ndof_per_entity_on_polygonal_cells(unit_poly_sd):
    # the dofs per entity do not depend on the grid, so they also describe the
    # elements of a virtual element space, whose cells are general polygons
    sd = unit_poly_sd
    num_entities = np.vstack(
        (
            np.diff(sd.cell_nodes().indptr),
            np.diff(sd.cell_faces.indptr),
            np.ones(sd.num_cells, dtype=int),
            np.zeros(sd.num_cells, dtype=int),
        )
    )

    for discr, known in [
        (pg.VLagrange1("test"), np.diff(sd.cell_nodes().indptr)),
        (pg.VRT0("test"), np.diff(sd.cell_faces.indptr)),
    ]:
        dofs = discr.ndof_per_entity(sd.dim) @ num_entities
        assert np.array_equal(dofs, known)


@pytest.mark.parametrize(
    "discr_class, known",
    [
        (pg.Lagrange1, pg.VecPwConstants),
        (pg.Lagrange2, pg.VecPwLinears),
        (pg.PwQuadratics, pg.VecPwLinears),
        (pg.RT1, pg.MatPwLinears),
        (pg.VecLagrange2, pg.MatPwLinears),
    ],
)
def test_get_broken_grad_discr(discr_class, known):
    assert discr_class("test").get_broken_grad_discr() is known


@pytest.mark.parametrize(
    "method",
    [
        "assemble_lumped_matrix",
        "proj_to_higher_PwPolynomials",
        "assemble_dofs_of_monomials",
        "assemble_global_to_local_dofs",
    ],
)
def test_virtual_methods_not_implemented(method, unit_poly_sd):
    discr = pg.PwMLinears()
    with pytest.raises(NotImplementedError, match="PwMLinears"):
        getattr(discr, method)(unit_poly_sd)


def test_compute_mean_weight_of_tensor(unit_poly_sd):
    # The value in the direction normal to the grid is not taken into account
    K = np.array([[3, 1, 0], [1, 2, 0], [0, 0, 100]])
    tensor = pg.constant_tensor(unit_poly_sd.num_cells, K)
    data = pp.initialize_data({}, "test", {pg.SECOND_ORDER_TENSOR: tensor})

    mean_weight = pg.VRT0("test").compute_mean_weight(unit_poly_sd, data)
    assert np.allclose(mean_weight, 2.5), f"Weights {mean_weight} != 2.5"


def test_compute_mean_weight_of_scalar(unit_poly_sd):
    weight = 1 + unit_poly_sd.cell_centers[0]
    data = pp.initialize_data({}, "test", {pg.WEIGHT: weight})

    mean_weight = pg.VRT0("test").compute_mean_weight(unit_poly_sd, data)
    assert np.allclose(mean_weight, weight), f"Weights {mean_weight} != {weight}"


def test_broken_directional_derivative_of_matrix_valued(unit_sd_2d):
    vector_field = np.ones((pg.AMBIENT_DIM, unit_sd_2d.num_cells))
    with pytest.raises(NotImplementedError):
        pg.MatPwLinears().assemble_broken_directional_derivative(
            unit_sd_2d, vector_field
        )

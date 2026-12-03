"""Module contains general tests for all discretizations."""

import numpy as np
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
    "method", ["assemble_lumped_matrix", "proj_to_higher_PwPolynomials"]
)
def test_virtual_methods_not_implemented(method, unit_poly_sd):
    discr = pg.PwMLinears()
    with pytest.raises(NotImplementedError, match="PwMLinears"):
        getattr(discr, method)(unit_poly_sd)


# All the discretizations that can be built from a keyword
DISCRETIZATIONS = [
    pg.Lagrange1,
    pg.Lagrange2,
    pg.PwConstants,
    pg.PwLinears,
    pg.PwQuadratics,
    pg.PwMConstants,
    pg.PwMLinears,
    pg.RT0,
    pg.BDM1,
    pg.RT1,
    pg.NedelecR0,
    pg.NedelecF1,
    pg.VLagrange1,
    pg.VRT0,
    pg.VBDM1,
    pg.VecLagrange1,
    pg.VecLagrange2,
    pg.VecPwConstants,
    pg.VecPwLinears,
    pg.VecPwQuadratics,
    pg.VecPwMConstants,
    pg.VecPwMLinears,
    pg.VecVLagrange1,
    pg.VecRT0,
    pg.VecBDM1,
    pg.VecRT1,
    pg.VecVRT0,
    pg.MatLagrange1,
    pg.MatPwConstants,
    pg.MatPwLinears,
    pg.MatPwQuadratics,
    pg.SymMatPwConstants,
    pg.SymMatPwLinears,
    pg.SymMatPwQuadratics,
]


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


@pytest.mark.parametrize("discr_class", DISCRETIZATIONS)
def test_methods_on_dims(discr_class, unit_sd):
    discr = discr_class("test")
    if unit_sd.dim not in discr.dims:
        pytest.skip(f"{discr_class.__name__} is not defined in {unit_sd.dim}D")
    check_methods_on_grid(discr, unit_sd)


@pytest.mark.parametrize(
    "discr_class", [cls for cls in DISCRETIZATIONS if 0 in cls.dims]
)
def test_methods_on_point_grid(discr_class, ref_sd_0d):
    check_methods_on_grid(discr_class("test"), ref_sd_0d)

"""Module contains general tests for all discretizations."""

import numpy as np
import porepy as pp
import pytest
import sympy as sp

import pygeon as pg


@pytest.fixture(
    params=[
        pg.Lagrange1,
        pg.Lagrange2,
        pg.RT0,
        pg.BDM1,
        pg.RT1,
        pg.NedelecR0,
        pg.NedelecF1,
    ]
)
def discr(request: pytest.FixtureRequest) -> pg.Discretization:
    return request.param("test")


def test_string_repr():
    discr = pg.PwConstants("test")
    repr = str(discr)
    known = "Discretization of type PwConstants with keyword test"

    assert repr == known


def test_cochain_property(discr, unit_sd):
    if isinstance(discr, (pg.NedelecR0, pg.NedelecF1)) and unit_sd.dim == 1:
        pytest.skip("No Nedelec spaces in 1D")

    unit_sd.compute_geometry()

    Diff = discr.assemble_diff_matrix(unit_sd)
    range_discr = discr.get_range_discr_class(unit_sd.dim)(discr.keyword)
    range_Diff = range_discr.assemble_diff_matrix(unit_sd)

    prod = range_Diff @ Diff
    assert np.allclose(prod.data, 0)


def test_eval_at_cc(discr, unit_sd):
    Pi_child = discr.eval_at_cell_centers(unit_sd)
    Pi_super = pg.Discretization.eval_at_cell_centers(discr, unit_sd)

    assert np.allclose((Pi_child - Pi_super).data, 0)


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
    "dim, known",
    [(1, [2, 1, 0, 0]), (2, [3, 3, 1, 0]), (3, [4, 6, 4, 1])],
)
def test_num_entities_of_reference_element(_ref_elements_dict, dim, known):
    assert np.array_equal(_ref_elements_dict[dim].num_entities(), known)


def test_num_entities(unit_sd):
    num_entities = unit_sd.num_entities()

    assert num_entities[0] == unit_sd.num_nodes
    assert num_entities[1] == unit_sd.num_edges
    assert num_entities[unit_sd.dim] == unit_sd.num_cells
    assert np.all(num_entities[unit_sd.dim + 1 :] == 0)


def test_num_entities_of_point_grid(ref_sd_0d):
    # a point grid has a single cell and no nodes
    assert np.array_equal(ref_sd_0d.num_entities(), [1, 0, 0, 0])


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
    "discr_class",
    [
        pg.Lagrange1,
        pg.Lagrange2,
        pg.PwLinears,
        pg.PwQuadratics,
        pg.VecPwLinears,
        pg.VecPwQuadratics,
        pg.RT0,
        pg.BDM1,
        pg.VecLagrange1,
        pg.VecLagrange2,
    ],
)
def test_broken_directional_derivative(discr_class, tilted_sd):
    # With u in the space and beta constant, both in the ambient coordinates,
    # beta . grad u on the grid is (P beta) . grad u, with P the projection on the
    # plane of the grid, for each component of u in the plane: a polynomial of one
    # order less, interpolated exactly by the piecewise polynomials of that order
    sd = tilted_sd
    P = sd.rotation_matrix.T @ sd.rotation_matrix
    discr = discr_class("test")
    k = discr.poly_order

    x, y, z = pg.exact.coordinates()
    if discr_class is pg.RT0:
        u = [0.3 + 1.5 * x, -0.7 + 1.5 * y, 1.1 + 1.5 * z]
    else:
        u = [(1 + x + 2 * y + z) ** k, (2 - x + y - z) ** k, (x - y + 2 * z) ** k]
    beta = np.array([1.0, 2.0, 3.0])
    f = [sum(b * g for b, g in zip(P @ beta, pg.exact.gradient(u_i))) for u_i in u]
    if discr.tensor_order == pg.SCALAR:
        u_ex, f_ex = u[0], f[0]
    else:
        u_ex, f_ex = sp.Matrix(u), sp.Matrix(f)

    low = pg.get_PwPolynomials(k - 1, discr.tensor_order)("test")
    u_h = discr.interpolate(sd, pg.exact.to_callable(u_ex))
    f_h = low.interpolate(sd, pg.exact.to_callable(f_ex))
    vector_field = np.tile(beta.reshape((-1, 1)), sd.num_cells)

    dir_der = discr.assemble_broken_directional_derivative(sd, vector_field)
    assert np.allclose(dir_der @ u_h, f_h)


@pytest.fixture
def field(discr_class: type) -> sp.Expr | sp.Matrix:
    """
    A function in the space of discr_class, in the ambient coordinates: a polynomial
    of the order of the space for the scalar spaces, and linear for the vector and the
    matrix ones, with each vector of the form a + c x for the Raviart-Thomas spaces of
    lowest order, and symmetric for the symmetric spaces.
    """
    x = sp.Matrix(pg.exact.coordinates())
    a = sp.Matrix([0.3, -0.7, 1.1])
    c = sp.Matrix([1.0, -0.5, 2.0])
    A = sp.Matrix([[1.0, 2.0, -1.0], [0.5, -1.0, 2.0], [3.0, 1.0, 1.0]])
    w = c.dot(x)

    match discr_class.tensor_order, discr_class:
        case pg.SCALAR, _:
            return (1 + x[0] + 2 * x[1] + x[2]) ** discr_class.poly_order
        case pg.VECTOR, pg.RT0 | pg.VRT0:
            return a + 1.5 * x
        case pg.VECTOR, _:
            return a + A * x
        case pg.MATRIX, pg.VecRT0 | pg.VecVRT0:
            return a * sp.ones(1, 3) + c * x.T
        case pg.MATRIX, _ if "Sym" in discr_class.__name__:
            return (A + A.T) * (1 + w)
        case _:
            return A + w * A.T


@pytest.mark.parametrize(
    "discr_class",
    [
        pg.Lagrange1,
        pg.Lagrange2,
        pg.PwConstants,
        pg.PwLinears,
        pg.PwQuadratics,
        pg.RT0,
        pg.BDM1,
        pg.RT1,
        pg.VecLagrange1,
        pg.VecLagrange2,
        pg.VecPwConstants,
        pg.VecPwLinears,
        pg.VecPwQuadratics,
        pg.VecVLagrange1,
        pg.MatLagrange1,
        pg.MatPwConstants,
        pg.MatPwLinears,
        pg.MatPwQuadratics,
        pg.SymMatPwConstants,
        pg.SymMatPwLinears,
        pg.SymMatPwQuadratics,
        pg.VecRT0,
        pg.VecBDM1,
        pg.VecRT1,
        pg.VLagrange1,
        pg.VRT0,
        pg.VecVRT0,
    ],
)
@pytest.mark.parametrize("tilted", [False, True])
def test_interpolate_and_eval(discr_class, field, tilted, unit_sd, tilted_sd):
    # The functions are given in the ambient coordinates, and their evaluation at the
    # cell centers is in the ambient coordinates as well, projected on the plane of
    # the grid: f for a scalar, P f for a vector and P F P for a matrix
    sd = tilted_sd if tilted else unit_sd
    P = sd.rotation_matrix.T @ sd.rotation_matrix
    discr = discr_class("test")

    func = pg.exact.to_callable(field)
    match discr.tensor_order:
        case pg.SCALAR:
            known = func(sd.cell_centers)
        case pg.VECTOR:
            known = P @ func(sd.cell_centers)
        case pg.MATRIX:
            known = np.einsum("ij,jkc,kl->ilc", P, func(sd.cell_centers), P)

    eval_h = discr.eval_at_cell_centers(sd) @ discr.interpolate(sd, func)
    assert np.allclose(eval_h, known.reshape((-1, sd.num_cells)).ravel())


def rotate(sd: pg.Grid) -> tuple[np.ndarray, pg.Grid]:
    """The rotation Q by pi / 3 about (1, 2, 3) and the grid rotated by it."""
    Q = pp.map_geometry.rotation_matrix(np.pi / 3, np.array([1.0, 2.0, 3.0]))
    rotated_sd = sd.copy(keep_history=False)
    rotated_sd.nodes = Q @ rotated_sd.nodes
    rotated_sd.compute_geometry()
    return Q, rotated_sd


@pytest.mark.parametrize(
    "discr_class, method",
    [
        (pg.RT0, "assemble_mass_matrix"),
        (pg.RT0, "assemble_lumped_matrix"),
        (pg.BDM1, "assemble_mass_matrix"),
        (pg.BDM1, "assemble_lumped_matrix"),
        (pg.RT1, "assemble_mass_matrix"),
        (pg.RT1, "assemble_lumped_matrix"),
        (pg.VRT0, "assemble_mass_matrix"),
    ],
)
def test_mass_matrices_are_invariant_under_rotation(discr_class, method, unit_sd):
    # The dofs are the fluxes through the faces, which do not change when the grid is
    # rotated by Q and a tensor K, given in the ambient coordinates, to Q K Q^T: the
    # matrices coincide
    Q, rotated_sd = rotate(unit_sd)
    discr = discr_class("test")

    K = np.array([[3.0, 1.0, 0.5], [1.0, 2.0, 0.3], [0.5, 0.3, 1.0]])

    matrices = []
    for sd, K_sd in ((unit_sd, K), (rotated_sd, Q @ K @ Q.T)):
        param = {pg.SECOND_ORDER_TENSOR: pg.constant_tensor(sd.num_cells, K_sd)}
        data = pp.initialize_data({}, "test", param)
        matrices.append(getattr(discr, method)(sd, data))

    assert np.allclose((matrices[0] - matrices[1]).data, 0)


@pytest.mark.parametrize(
    "discr_class, method",
    [
        (pg.VecRT0, "assemble_mass_matrix_elasticity"),
        (pg.VecRT0, "assemble_lumped_matrix_elasticity"),
        (pg.VecRT0, "assemble_mass_matrix_cosserat"),
        (pg.VecRT0, "assemble_lumped_matrix_cosserat"),
        (pg.VecBDM1, "assemble_mass_matrix_elasticity"),
        (pg.VecBDM1, "assemble_lumped_matrix_elasticity"),
    ],
)
def test_inner_products_are_invariant_under_rotation(
    discr_class, method, field, unit_sd
):
    # The dofs are the components of the rows of the tensor along the rows of
    # sd.rotation_matrix, which change when the grid is rotated by Q, so that the
    # matrices differ. Rotating a tensor field F to Q F(Q^T x) Q^T, the inner products
    # of the interpolants do not change, since all the data are given in the ambient
    # coordinates
    if "cosserat" in method and unit_sd.dim == 1:
        pytest.skip("No Cosserat in 1D")

    Q_np, rotated_sd = rotate(unit_sd)
    Q = sp.Matrix(Q_np)
    discr = discr_class("test")

    x = sp.Matrix(pg.exact.coordinates())
    rotate_x = dict(zip(x, Q.T * x))
    u_rot = Q * field.subs(rotate_x, simultaneous=True) * Q.T
    lame = {pg.LAME_MU: 0.7, pg.LAME_LAMBDA: 1.3, pg.LAME_MU_COSSERAT: 0.4}
    data = pp.initialize_data({}, "test", lame)

    energies = []
    for sd, u_ex in zip((unit_sd, rotated_sd), (field, u_rot)):
        u_h = discr.interpolate(sd, pg.exact.to_callable(u_ex))
        energies.append(u_h @ getattr(discr, method)(sd, data) @ u_h)

    assert np.isclose(*energies)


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

"""Module contains tests to validate the Poincare operator."""

from pathlib import Path

import numpy as np
import porepy as pp
import pytest
import scipy.sparse as sps

import pygeon as pg


@pytest.fixture(scope="session")
def poin(unit_sd: pg.Grid) -> pg.Poincare:
    mdg = pg.as_mdg(unit_sd)
    return pg.Poincare(mdg)


GEO_DIR = Path(__file__).parents[2] / "geo_files"


def poin_from_geo(geo_file: Path, dim: int) -> pg.Poincare:
    mdg = pp.fracs.fracture_importer.dfm_from_gmsh(geo_file, dim)
    pg.convert_from_pp(mdg)
    mdg.compute_geometry()

    return pg.Poincare(mdg)


def poin_from_donuts(tmp_path: Path, **params: float) -> pg.Poincare:
    """
    Fills in the parameters n_tori, spacing, major_radius, minor_radius, and mesh_size
    of the template missing_donuts.geo_template. The geo and msh files are written to
    tmp_path, so that they stay out of the repository and parallel runs do not
    overwrite each other.
    """
    header = "".join(f"{key} = {val};\n" for key, val in params.items())
    template = (GEO_DIR / "missing_donuts.geo_template").read_text()

    geo_file = tmp_path / "missing_donuts.geo"
    geo_file.write_text(header + template)

    return poin_from_geo(geo_file, 3)


@pytest.mark.parametrize("k", range(1, 4))
def test_chain_property_sd(poin, k):
    """
    Check the chain property, i.e. whether pp=0
    """
    if k > poin.dim:
        pytest.skip("No k-forms with k larger than the dimension")

    f = np.random.rand(poin.bar_spaces[k].size)
    pf = poin.apply(k, f)
    ppf = poin.apply(k - 1, pf)

    assert np.allclose(ppf, 0)


@pytest.mark.parametrize("k", range(0, 4))
def test_decomposition(poin, k):
    """
    For given f, check whether the decomposition (pd + pd + q) f = f holds
    """
    if k > poin.dim:
        pytest.skip("No k-forms with k larger than the dimension")

    f = np.random.rand(poin.bar_spaces[k].size)
    pdf, dpf, qf = poin.decompose(k, f)
    assert np.allclose(f, pdf + dpf + qf)


@pytest.mark.parametrize("k", range(0, 4))
def test_solve_subproblem(poin, k):
    if k > poin.dim:
        pytest.skip("No k-forms with k larger than the dimension")

    ndof = poin.bar_spaces[k].size
    system = sps.eye(ndof)

    sol = poin.solve_subproblem(k, system, np.zeros(ndof))

    assert np.allclose(sol, 0)


def test_euler_char(poin):
    poin_euler = poin.compute_euler_char()
    mdg_euler = poin.mdg.compute_euler_char()

    assert poin_euler == mdg_euler


def check_cohomology(poin: pg.Poincare, betti: list[int]) -> None:
    for k in range(poin.dim + 1):
        assert poin.hom_basis[k].shape[1] == betti[k]
        test_decomposition(poin, k)
    test_euler_char(poin)


def test_two_holes_2D():
    poin = poin_from_geo(GEO_DIR / "two_holes_2D.geo", 2)
    check_cohomology(poin, [1, 2, 0])


@pytest.mark.parametrize(
    "n_tori, spacing, major_radius, minor_radius, mesh_size, betti",
    [
        # The relevant cycles are combinations of the boundary cycles and share a node
        (3, 0.25, 0.14, 0.08, 0.5, [1, 3, 1, 0]),
        # The tori overlap so much that they enclose a third hole.
        (2, 0.25, 0.2, 0.07, 0.15, [1, 3, 1, 0]),
    ],
)
def test_cohomology_of_donuts(
    tmp_path, n_tori, spacing, major_radius, minor_radius, mesh_size, betti
):
    poin = poin_from_donuts(
        tmp_path,
        n_tori=n_tori,
        spacing=spacing,
        major_radius=major_radius,
        minor_radius=minor_radius,
        mesh_size=mesh_size,
    )
    check_cohomology(poin, betti)


def test_harmonic_form_computation(tmp_path):
    poin = poin_from_donuts(
        tmp_path,
        n_tori=1,
        spacing=0.0,
        major_radius=0.3,
        minor_radius=0.2,
        mesh_size=0.5,
    )
    check_cohomology(poin, [1, 1, 1, 0])

    basis_0 = poin.compute_basis_harmonic_forms(0)
    assert np.allclose(basis_0, 1)

    basis_1 = poin.compute_basis_harmonic_forms(1)
    assert np.any(basis_1)
    assert np.allclose(pg.curl(poin.mdg) @ basis_1, 0)
    assert np.allclose(pg.grad(poin.mdg).T @ pg.ridge_mass(poin.mdg) @ basis_1, 0)

    # each column has unit norm in the default mass matrix
    mass = pg.ridge_mass(poin.mdg)
    assert np.allclose(np.diag(basis_1.T @ mass @ basis_1), 1)


def test_linking_number_failure(unit_sd_1d):
    # A closed square and an open segment that pierces it
    U = np.array(
        [
            [0, 1, 1, 0, 0],
            [0, 0, 1, 1, 0],
            [0, 0, 0, 0, 0],
        ],
        dtype=float,
    )
    P = np.array(
        [
            [0.5, 0.5],
            [0.5, 0.5],
            [-1, 1],
        ]
    )

    poin = pg.Poincare(pg.as_mdg(unit_sd_1d))
    with pytest.raises(RuntimeError, match="not an integer"):
        poin.compute_linking_number(U, P)


@pytest.mark.parametrize("reverse_U, linking_number", [(False, -1), (True, 1)])
def test_linking_number_of_squares(unit_sd_1d, reverse_U, linking_number):
    # The unit square in the xy-plane, counterclockwise seen from +z, and a square in
    # the plane y = 0.5 that passes through it in the -z direction
    U = np.array(
        [
            [0, 1, 1, 0, 0],
            [0, 0, 1, 1, 0],
            [0, 0, 0, 0, 0],
        ],
        dtype=float,
    )
    P = np.array(
        [
            [0.5, 2, 2, 0.5, 0.5],
            [0.5, 0.5, 0.5, 0.5, 0.5],
            [-1, -1, 1, 1, -1],
        ],
        dtype=float,
    )
    if reverse_U:
        U = U[:, ::-1]

    poin = pg.Poincare(pg.as_mdg(unit_sd_1d))
    assert poin.compute_linking_number(U, P) == linking_number

    # Moving one of the squares away unlinks them
    assert poin.compute_linking_number(U, P + np.array([[3.0], [0], [0]])) == 0


def test_shifted_polygon_failure(tmp_path):
    # The tori overlap so much that the enclosed hole is nearly closed, and the
    # boundary surface touches itself at a single node on one of the cycles
    with pytest.raises(RuntimeError, match="touches itself"):
        poin_from_donuts(
            tmp_path,
            n_tori=2,
            spacing=0.25,
            major_radius=0.2,
            minor_radius=0.075,
            mesh_size=0.5,
        )


@pytest.mark.parametrize(
    "G",
    [
        np.array([[1, 1, 1], [0, 0, 0], [0, 0, 0]]),
        np.array([[2, 3], [0, 0]]),
        np.array([[0, -1, -1, 0], [0, 0, 0, 0], [0, 0, 0, 0], [0, 0, -1, 0]]),
    ],
)
def test_integer_null_space(unit_sd_1d, G):
    poin = pg.Poincare(pg.as_mdg(unit_sd_1d))
    coeffs = poin.integer_null_space(G)

    assert coeffs.dtype == int
    assert np.all(G @ coeffs == 0)
    assert np.all(np.gcd.reduce(coeffs, axis=0) == 1)

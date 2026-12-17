"""Module contains tests of the Bernstein basis on the reference simplex."""

import numpy as np
import pytest

import pygeon as pg


@pytest.fixture(params=[(dim, order) for dim in [1, 2, 3] for order in range(5)])
def basis(request: pytest.FixtureRequest) -> pg.BernsteinBasis:
    return pg.BernsteinBasis(*request.param)


def random_points(dim: int, num: int = 7) -> np.ndarray:
    # Points in barycentric coordinates, one per column
    pts = np.random.default_rng(0).random((dim + 1, num))
    return pts / pts.sum(axis=0)


def test_partition_of_unity(basis):
    values = basis.eval_at_pts(random_points(basis.dim))
    assert np.allclose(values.sum(axis=1), 1)


def test_change_of_basis(basis):
    assert np.allclose(
        basis.to_lagrange() @ basis.to_bernstein(),
        np.eye(len(basis.multi_indices)),
    )
    if basis.order <= 1:
        # The Bernstein and the Lagrange bases coincide
        assert np.allclose(basis.to_lagrange(), np.eye(len(basis.multi_indices)))


def test_eval_lagrange(basis):
    # Each Lagrange basis function is one at its point and zero at the other ones
    values = basis.eval_lagrange(basis.lagrange_points())
    assert np.allclose(values, np.eye(len(basis.multi_indices)))


def test_mass(basis):
    # The integral of the partition of unity is the measure of the simplex
    assert np.isclose(basis.assemble_mass_matrix().sum(), 1)


def test_derivatives(basis):
    if basis.order == 0:
        pytest.skip("No derivatives of the constants")
    # (sum_i lambda_i)^k, with all the coefficients equal to one, has the
    # derivatives k (sum_i lambda_i)^(k - 1)
    ones = np.ones(len(basis.multi_indices))
    for der in basis.assemble_partial_derivatives():
        assert np.allclose(der @ ones, basis.order)


def test_l2_projection(basis):
    if basis.order == 0:
        pytest.skip("No order below the constants")
    # The polynomials of the order k - 1, written in this basis, are projected onto
    # themselves
    low = pg.BernsteinBasis(basis.dim, basis.order - 1)
    low_in_basis = basis.to_bernstein() @ low.eval_at_pts(basis.lagrange_points())
    projection = basis.assemble_l2_projection(low) @ low_in_basis
    assert np.allclose(projection, np.eye(len(low.multi_indices)))


def test_multi_indices_order():
    # The order 3 on a triangle, as in the docstring of pg.PwPolynomials: the
    # vertices, the edges x0 x1, x0 x2, x1 x2, and the barycenter
    known = [
        [3, 0, 0],
        [0, 3, 0],
        [0, 0, 3],
        [2, 1, 0],
        [1, 2, 0],
        [2, 0, 1],
        [1, 0, 2],
        [0, 2, 1],
        [0, 1, 2],
        [1, 1, 1],
    ]
    assert np.array_equal(pg.BernsteinBasis(2, 3).multi_indices, known)

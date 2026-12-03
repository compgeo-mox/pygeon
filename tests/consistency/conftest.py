"""
Module containing the fixtures shared by the consistency tests of the discretizations.
"""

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

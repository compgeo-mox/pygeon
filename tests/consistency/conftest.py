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
        pg.MatPwMConstants,
        pg.SymMatPwConstants,
        pg.SymMatPwLinears,
        pg.SymMatPwQuadratics,
    ],
    ids=lambda discr_class: discr_class.__name__,
)
def discr_class(request: pytest.FixtureRequest) -> type[pg.Discretization]:
    """
    Each discretization of PyGeoN.
    """
    return request.param


@pytest.fixture
def field(discr_class: type[pg.Discretization]) -> sp.Expr | sp.Matrix:
    """
    A function in the space of discr_class, in the ambient coordinates: a polynomial
    of the order of the space for the scalar spaces and for the vector spaces of
    positive order, and linear for the other ones, with each vector of the form a + c x
    for the Raviart-Thomas spaces of lowest order, a + A x + (c . x) x for RT1 and
    a + c × x for the Nédélec space of lowest order, and symmetric for the symmetric
    spaces.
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
        case pg.VECTOR, pg.RT1:
            return a + A * x + w * x
        case pg.VECTOR, pg.NedelecR0:
            return a + c.cross(x)
        case pg.VECTOR, _:
            return (a + A * x) * (1 + w) ** max(discr_class.poly_order - 1, 0)
        case pg.MATRIX, pg.VecRT0 | pg.VecVRT0:
            return a * sp.ones(1, 3) + c * x.T
        case pg.MATRIX, _ if "Sym" in discr_class.__name__:
            return (A + A.T) * (1 + w)
        case _:
            return A + w * A.T

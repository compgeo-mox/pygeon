"""
Module containing the fixtures shared by the consistency tests of the discretizations.
"""

import inspect

import pytest
import sympy as sp

import pygeon as pg

# The discretizations are the classes of PyGeoN that set the polynomial order
discr_classes = [
    cls
    for cls in vars(pg).values()
    if inspect.isclass(cls)
    and issubclass(cls, pg.Discretization)
    and hasattr(cls, "poly_order")
]


@pytest.fixture(params=discr_classes, ids=lambda discr_class: discr_class.__name__)
def discr_class(request: pytest.FixtureRequest) -> type[pg.Discretization]:
    """
    Each discretization of PyGeoN.
    """
    return request.param


@pytest.fixture
def discr(discr_class: type[pg.Discretization], unit_sd: pg.Grid) -> pg.Discretization:
    """
    Each discretization of PyGeoN, on the unit grids of the dimensions on which it is
    defined.
    """
    if not discr_class.defined_on_dim[unit_sd.dim]:
        pytest.skip(f"{discr_class.__name__} is not defined in {unit_sd.dim}D")
    return discr_class("test")


@pytest.fixture
def no_lumped() -> tuple[type[pg.Discretization], ...]:
    """
    The discretizations that do not implement the lumped mass matrix.
    """
    return (
        pg.PwMConstants,
        pg.PwMLinears,
        pg.VecPwMConstants,
        pg.VecPwMLinears,
        pg.MatPwMConstants,
        pg.VBDM1,
    )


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

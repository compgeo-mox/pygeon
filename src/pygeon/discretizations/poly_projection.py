"""Utilities for constructing and projecting onto piecewise polynomial spaces."""

from typing import Type

import scipy.sparse as sps

import pygeon as pg


def get_PwPolynomials(
    poly_order: int, tensor_order: int
) -> Type[pg.PwPolynomials] | Type[pg.VecPwPolynomials]:
    """
    Returns the piecewise polynomial discretization class based on the polynomial
    order and the tensor order.

    Args:
        poly_order (int): The polynomial order.
        tensor_order (int): The tensor order.

    Returns:
        Type[pg.PwPolynomials] | Type[pg.VecPwPolynomials]: The corresponding
        piecewise polynomial discretization class.

    Raises:
        NotImplementedError: If the polynomial or the tensor order is not supported.
    """
    pwp_dict: dict[
        tuple[int, int],
        Type[pg.PwPolynomials] | Type[pg.VecPwPolynomials],
    ] = {
        (0, pg.SCALAR): pg.PwConstants,
        (1, pg.SCALAR): pg.PwLinears,
        (2, pg.SCALAR): pg.PwQuadratics,
        (0, pg.VECTOR): pg.VecPwConstants,
        (1, pg.VECTOR): pg.VecPwLinears,
        (2, pg.VECTOR): pg.VecPwQuadratics,
        (0, pg.MATRIX): pg.MatPwConstants,
        (1, pg.MATRIX): pg.MatPwLinears,
        (2, pg.MATRIX): pg.MatPwQuadratics,
    }
    if (poly_order, tensor_order) not in pwp_dict:
        raise NotImplementedError(
            "Unsupported polynomial order {:} and tensor order {:}.".format(
                poly_order, tensor_order
            )
        )
    return pwp_dict[(poly_order, tensor_order)]


def get_PwMonomials(
    poly_order: int, tensor_order: int
) -> Type[pg.PwPolynomials] | Type[pg.VecPwPolynomials]:
    """
    Returns the piecewise monomial discretization class based on the polynomial
    order and the tensor order.

    Args:
        poly_order (int): The polynomial order.
        tensor_order (int): The tensor order.

    Returns:
        Type[pg.PwPolynomials] | Type[pg.VecPwPolynomials]: The corresponding
        piecewise polynomial discretization class.

    Raises:
        NotImplementedError: If the polynomial or the tensor order is not supported.
    """
    pwp_dict: dict[
        tuple[int, int],
        Type[pg.PwPolynomials] | Type[pg.VecPwPolynomials],
    ] = {
        (0, pg.SCALAR): pg.PwMConstants,
        (1, pg.SCALAR): pg.PwMLinears,
        (2, pg.SCALAR): pg.PwMQuadratics,
        (0, pg.VECTOR): pg.VecPwMConstants,
        (1, pg.VECTOR): pg.VecPwMLinears,
        (0, pg.MATRIX): pg.MatPwMConstants,
    }
    if (poly_order, tensor_order) not in pwp_dict:
        raise NotImplementedError(
            "Unsupported polynomial order {:} and tensor order {:}.".format(
                poly_order, tensor_order
            )
        )
    return pwp_dict[(poly_order, tensor_order)]


def proj_to_PwPolynomials(
    discr: pg.Discretization, sd: pg.Grid, poly_order: int
) -> sps.csc_array:
    """
    Constructs a projection operator to piecewise polynomial spaces of a specified
    order, composing the projections to the higher or lower orders.

    Args:
        discr (pg.Discretization): The current discretization object.
        sd (pg.Grid): The grid on which the projection is performed.
        poly_order (int): The target polynomial order for the projection.

    Returns:
        sps.csc_array: A sparse matrix representing the projection operator to the
        specified piecewise polynomial space.
    """
    pi = discr.proj_to_PwPolynomials(sd)

    current_poly_order = discr.poly_order

    while current_poly_order < poly_order:
        poly_discr = discr.get_PwPolynomials(current_poly_order, discr.tensor_order)(
            discr.keyword
        )
        pi = poly_discr.proj_to_higher_PwPolynomials(sd) @ pi
        current_poly_order += 1

    while current_poly_order > poly_order:
        poly_discr = discr.get_PwPolynomials(current_poly_order, discr.tensor_order)(
            discr.keyword
        )
        pi = poly_discr.proj_to_lower_PwPolynomials(sd) @ pi
        current_poly_order -= 1

    return pi

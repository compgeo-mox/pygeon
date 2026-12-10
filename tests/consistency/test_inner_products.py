"""Module contains the consistency tests of the inner products."""

import numpy as np
import porepy as pp
import pytest

import pygeon as pg


def test_inner_products_are_invariant_under_rotation(discr, field, unit_sd, request):
    # Rotating the grid by Q, a field f to f(Q^T x), Q f(Q^T x) or Q f(Q^T x) Q^T for
    # a scalar, a vector or a matrix, and the tensor K to Q K Q^T, the inner products
    # of the interpolants do not change, since all the data are given in the ambient
    # coordinates. The matrices themselves change, unless the dofs do not depend on
    # the orientation of the grid, as the fluxes of the H(div) spaces
    if isinstance(discr, pg.VBDM1):
        request.applymarker(
            pytest.mark.xfail(reason="Wrong on grids out of the xy plane, see #391")
        )

    # The inner products of the discretization, without the ones not implemented
    methods = [
        "assemble_mass_matrix",
        "assemble_lumped_matrix",
        "assemble_mass_matrix_elasticity",
        "assemble_lumped_matrix_elasticity",
        "assemble_mass_matrix_cosserat",
        "assemble_lumped_matrix_cosserat",
    ]
    methods = [method for method in methods if hasattr(discr, method)]
    no_lumped = (
        pg.PwMConstants,
        pg.PwMLinears,
        pg.VecPwMConstants,
        pg.VecPwMLinears,
        pg.MatPwMConstants,
        pg.VBDM1,
    )
    if isinstance(discr, no_lumped):
        methods = [method for method in methods if "lumped" not in method]
    if unit_sd.dim == 1:
        methods = [method for method in methods if "cosserat" not in method]

    Q = pp.map_geometry.rotation_matrix(np.pi / 3, np.array([1.0, 2.0, 3.0]))
    rotated_sd = unit_sd.copy(keep_history=False)
    rotated_sd.nodes = Q @ rotated_sd.nodes
    rotated_sd.compute_geometry()

    # The field and the field rotated with Q
    func = pg.exact.to_callable(field)
    match discr.tensor_order:
        case pg.SCALAR:
            rotated_func = lambda x: func(Q.T @ x)
        case pg.VECTOR:
            rotated_func = lambda x: Q @ func(Q.T @ x)
        case pg.MATRIX:
            rotated_func = lambda x: np.einsum("ij,jkc,lk->ilc", Q, func(Q.T @ x), Q)

    K = np.array([[3.0, 1.0, 0.5], [1.0, 2.0, 0.3], [0.5, 0.3, 1.0]])
    params = {pg.LAME_MU: 0.7, pg.LAME_LAMBDA: 1.3, pg.LAME_MU_COSSERAT: 0.4}

    # The inner products of the interpolant with itself, one row for each grid
    energies = np.empty((2, len(methods)))
    for row, (sd, sd_func, K_sd) in enumerate(
        ((unit_sd, func, K), (rotated_sd, rotated_func, Q @ K @ Q.T))
    ):
        params[pg.SECOND_ORDER_TENSOR] = pg.constant_tensor(sd.num_cells, K_sd)
        data = pp.initialize_data({}, "test", params)
        u_h = discr.interpolate(sd, sd_func)
        for col, method in enumerate(methods):
            energies[row, col] = u_h @ getattr(discr, method)(sd, data) @ u_h

    assert np.allclose(energies[0], energies[1]), (
        f"Energies of {methods}: {energies[0]} on the grid, {energies[1]} rotated"
    )

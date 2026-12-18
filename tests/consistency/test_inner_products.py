"""Module contains the consistency tests of the inner products."""

from collections.abc import Callable

import numpy as np
import porepy as pp
import pytest

import pygeon as pg

inner_products = [
    "assemble_mass_matrix",
    "assemble_lumped_matrix",
    "assemble_mass_matrix_elasticity",
    "assemble_lumped_matrix_elasticity",
    "assemble_mass_matrix_cosserat",
    "assemble_lumped_matrix_cosserat",
]


@pytest.mark.parametrize("method", inner_products)
def test_inner_products_are_invariant_under_rotation(
    discr, field, unit_sd, method, no_lumped, request
):
    # Rotating the grid by Q, a field f to f(Q^T x), Q f(Q^T x) or Q f(Q^T x) Q^T for
    # a scalar, a vector or a matrix, and the tensor K to Q K Q^T, the inner products
    # of the interpolants do not change, since all the data are given in the ambient
    # coordinates. The matrices themselves change, unless the dofs do not depend on
    # the orientation of the grid, as the fluxes of the H(div) spaces
    if not hasattr(discr, method):
        pytest.skip(f"{type(discr).__name__} has no {method}")
    if "lumped" in method and isinstance(discr, no_lumped):
        pytest.skip(f"{type(discr).__name__} has no lumped matrix")
    if "cosserat" in method and unit_sd.dim == 1:
        pytest.skip("No Cosserat inner products in 1D")
    if isinstance(discr, pg.VBDM1):
        request.applymarker(
            pytest.mark.xfail(reason="Wrong on grids out of the xy plane, see #391")
        )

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

    def energy(
        sd: pg.Grid, sd_func: Callable[[np.ndarray], np.ndarray], K_sd: np.ndarray
    ) -> float:
        """The inner product of the interpolant with itself, on the grid sd."""
        tensor = pg.constant_tensor(sd.num_cells, K_sd)
        data = pp.initialize_data(
            {}, "test", {**params, pg.SECOND_ORDER_TENSOR: tensor}
        )
        u_h = discr.interpolate(sd, sd_func)
        return u_h @ getattr(discr, method)(sd, data) @ u_h

    energy_on_grid = energy(unit_sd, func, K)
    energy_rotated = energy(rotated_sd, rotated_func, Q @ K @ Q.T)

    assert np.isclose(energy_on_grid, energy_rotated), (
        f"{method}: {energy_on_grid} on the grid, {energy_rotated} rotated"
    )

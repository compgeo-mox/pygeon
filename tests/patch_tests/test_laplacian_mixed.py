"""Module contains tests to validate the consistency between H(div) discretizations."""

from typing import Tuple

import numpy as np
import porepy as pp
import pytest
import scipy.sparse as sps

import pygeon as pg


@pytest.fixture(
    params=[
        (pg.RT0, pg.PwConstants),
        (pg.BDM1, pg.PwConstants),
        (pg.RT1, pg.PwLinears),
    ],
    ids=["RT0", "BDM1", "RT1"],
)
def discr(
    request: pytest.FixtureRequest,
) -> Tuple[pg.Discretization, pg.Discretization]:
    Disc_q, Disc_p = request.param
    return Disc_q("test"), Disc_p("test")


@pytest.mark.parametrize("use_lumped", [False, True])
def test_linear_distribution(discr, unit_sd, use_lumped):
    discr_q, discr_p = discr

    if isinstance(discr_q, pg.RT0) and use_lumped:
        pytest.skip("The lumped version of RT0 is not consistent")

    # Provide the solution
    def q_func(_):
        return np.array([-1, 2, 1])

    def p_func(x):
        return -q_func(x) @ x

    # assemble the saddle point problem
    if use_lumped:
        face_mass = discr_q.assemble_lumped_matrix(unit_sd)
    else:
        face_mass = discr_q.assemble_mass_matrix(unit_sd)
    cell_mass = discr_p.assemble_mass_matrix(unit_sd, None)
    div = cell_mass @ discr_q.assemble_diff_matrix(unit_sd)

    spp = sps.block_array([[face_mass, -div.T], [div, None]]).tocsc()

    # set the boundary conditions
    b_faces = unit_sd.tags["domain_boundary_faces"]
    bc_val = -discr_q.assemble_nat_bc(unit_sd, p_func, b_faces)

    rhs = np.zeros(spp.shape[0])
    rhs[: bc_val.size] += bc_val

    # solve the problem
    ls = pg.LinearSystem(spp, rhs)
    x = ls.solve()

    q = x[: bc_val.size]
    p = x[-discr_p.ndof(unit_sd) :]

    known_q = discr_q.interpolate(unit_sd, q_func)
    known_p = discr_p.interpolate(unit_sd, p_func)

    assert np.allclose(p, known_p)
    assert np.allclose(q, known_q)


def test_linear_flux_vbdm1(unit_poly_sd):
    # The gradient of a quadratic pressure is in the space, also on polygonal cells
    def q_func(x):
        return np.array([2 * x[0] + x[1], x[0] + 1, 0 * x[0]])

    discr_q = pg.VBDM1("test")
    discr_p = pg.PwMConstants("test")
    known_q = discr_q.interpolate(unit_poly_sd, q_func)

    # assemble the saddle point problem
    face_mass = discr_q.assemble_mass_matrix(unit_poly_sd)
    cell_mass = discr_p.assemble_mass_matrix(unit_poly_sd)
    div = cell_mass @ discr_q.assemble_diff_matrix(unit_poly_sd)

    spp = sps.block_array([[face_mass, -div.T], [div, None]]).tocsc()
    rhs = np.concatenate((np.zeros(known_q.size), div @ known_q))

    # impose the flux on the whole boundary, and the pressure in the first cell
    b_faces = unit_poly_sd.tags["domain_boundary_faces"]
    first_cell = np.arange(unit_poly_sd.num_cells) == 0
    ess_dofs = np.concatenate((np.tile(b_faces, 2), first_cell))
    ess_vals = np.concatenate((known_q, np.zeros(unit_poly_sd.num_cells)))

    ls = pg.LinearSystem(spp, rhs)
    ls.flag_ess_bc(ess_dofs, ess_vals)
    q = ls.solve()[: known_q.size]

    assert np.allclose(q, known_q), f"Largest error {np.max(np.abs(q - known_q))}"


def test_constant_flux_vbdm1_lumped(unit_poly_sd):
    # The lumped matrix is exact for the constant fluxes, also on polygonal cells
    sd = unit_poly_sd
    K = np.array([[2, 0.5, 0], [0.5, 1, 0], [0, 0, 1]])
    grad_p = np.array([2, -3, 0])

    def q_func(_):
        return -K @ grad_p

    def p_func(x):
        return 1 + grad_p @ x

    discr_q = pg.VBDM1("test")
    discr_p = pg.PwConstants("test")

    inv_K = pg.constant_tensor(sd.num_cells, np.linalg.inv(K))
    data = pp.initialize_data({}, "test", {pg.SECOND_ORDER_TENSOR: inv_K})

    # assemble the saddle point problem
    face_mass = discr_q.assemble_lumped_matrix(sd, data)
    cell_mass = discr_p.assemble_mass_matrix(sd)
    div = cell_mass @ discr_q.assemble_diff_matrix(sd)
    spp = sps.block_array([[face_mass, -div.T], [div, None]]).tocsc()

    # impose the pressure on the whole boundary
    b_faces = sd.tags["domain_boundary_faces"]
    bc_val = -discr_q.assemble_nat_bc(sd, p_func, b_faces)
    rhs = np.concatenate((bc_val, np.zeros(sd.num_cells)))

    x = pg.LinearSystem(spp, rhs).solve()
    known_q = discr_q.interpolate(sd, q_func)
    known_p = discr_p.interpolate(sd, p_func)
    error = np.max(np.abs(x - np.concatenate((known_q, known_p))))

    assert np.isclose(error, 0), f"Largest error {error}"


def test_convergence_2D(discr):
    # Provide the solution
    def q_func(x):
        return np.array([x[1] * x[0], 2 * x[0], 0 * x[0]])

    def p_func(x):
        return x[0]

    def g_func(x):
        ans = q_func(x)
        ans[0] += 1
        return ans

    def div_func(x):
        return x[1]

    discr_q, discr_p = discr

    h_list = np.array([1 / 6, 1 / 12])

    error_p = np.zeros_like(h_list)
    error_q = np.zeros_like(h_list)

    for ind, h in enumerate(h_list):
        sd = pg.unit_grid(2, h, as_mdg=False)
        sd.compute_geometry()
        h_list[ind] = sd.mesh_size

        # assemble the saddle point problem
        face_mass = discr_q.assemble_mass_matrix(sd)
        cell_mass = discr_p.assemble_mass_matrix(sd, None)
        div = cell_mass @ discr_q.assemble_diff_matrix(sd)

        spp = sps.bmat([[face_mass, -div.T], [div, None]]).tocsc()

        # set the boundary conditions
        b_faces = sd.tags["domain_boundary_faces"]
        bc_val = -discr_q.assemble_nat_bc(sd, p_func, b_faces)

        rhs = np.zeros(spp.shape[0])
        rhs[bc_val.size :] += discr_p.source_term(sd, div_func)
        rhs[: bc_val.size] += bc_val
        rhs[: bc_val.size] += discr_q.source_term(sd, g_func)

        # solve the problem
        ls = pg.LinearSystem(spp, rhs)
        x = ls.solve()

        q = x[: bc_val.size]
        p = x[-discr_p.ndof(sd) :]

        error_p[ind] = discr_p.error_l2(sd, p, p_func)
        error_q[ind] = discr_q.error_l2(sd, q, q_func)

    rates_p = np.log(error_p[1:] / error_p[:-1]) / np.log(h_list[1:] / h_list[:-1])
    rates_q = np.log(error_q[1:] / error_q[:-1]) / np.log(h_list[1:] / h_list[:-1])

    match type(discr_q):
        case pg.RT0:
            rates = [1, 1]
        case pg.BDM1:
            rates = [2, 1]
        case pg.RT1:
            rates = [2, 2]

    assert np.all(rates_q >= rates[0] - 0.1)
    assert np.all(rates_p >= rates[1] - 0.1)

"""Module contains a unit test for the standard grid computation."""

import numpy as np
import porepy as pp
import pytest

import pygeon as pg


def check_grid(sd: pg.Grid, dim: int, boundary: np.ndarray):
    assert sd.dim == dim

    # check if the boundary faces belong to the imposed boundary
    faces = sd.tags["domain_boundary_faces"]
    bf = sd.face_centers[:, faces]

    # check if the boundary nodes belong to the imposed boundary
    nodes = sd.tags["domain_boundary_nodes"]
    bn = sd.nodes[:, nodes]

    face_on_boundary = np.zeros(faces.sum(), dtype=bool)
    node_on_boundary = np.zeros(nodes.sum(), dtype=bool)
    for side in boundary:
        if dim == 2:
            dist_faces, _ = pp.geometry.distances.points_segments(
                bf[:2, :], side[:, 0], side[:, 1]
            )
            dist_nodes, _ = pp.geometry.distances.points_segments(
                bn[:2, :], side[:, 0], side[:, 1]
            )
        else:
            dist_faces, _, _ = pp.geometry.distances.points_polygon(bf, side)
            dist_nodes, _, _ = pp.geometry.distances.points_polygon(bn, side)

        face_on_boundary[np.isclose(dist_faces, 0).ravel()] = True
        node_on_boundary[np.isclose(dist_nodes, 0).ravel()] = True

    assert np.all(face_on_boundary)
    assert np.all(node_on_boundary)


def test_point_grid():
    sd = pg.unit_grid(0, mesh_size=1.0, as_mdg=False)

    assert sd.dim == 0
    assert sd.num_nodes == 0
    assert sd.num_faces == 0
    assert sd.num_cells == 1
    assert np.allclose(sd.cell_centers, 0)


def test_unit_square_mdg():
    mdg = pg.unit_grid(2, mesh_size=0.5)
    sd = mdg.subdomains(dim=2)[0]

    side_1 = np.array([[0, 1], [0, 0]])
    side_2 = np.array([[1, 1], [0, 1]])
    side_3 = np.array([[1, 0], [1, 1]])
    side_4 = np.array([[0, 0], [1, 0]])
    boundary = [side_1, side_2, side_3, side_4]

    check_grid(sd, 2, boundary)


def test_unit_square():
    sd = pg.unit_grid(2, mesh_size=0.5, as_mdg=False)

    side_1 = np.array([[0, 1], [0, 0]])
    side_2 = np.array([[1, 1], [0, 1]])
    side_3 = np.array([[1, 0], [1, 1]])
    side_4 = np.array([[0, 0], [1, 0]])
    boundary = [side_1, side_2, side_3, side_4]

    check_grid(sd, 2, boundary)


def test_unit_cube():
    sd = pg.unit_grid(3, mesh_size=0.5, as_mdg=False)

    side_1 = np.array([[0, 1, 1, 0], [0, 0, 1, 1], [0, 0, 0, 0]])
    side_2 = np.array([[1, 1, 1, 1], [0, 1, 1, 0], [0, 0, 1, 1]])
    side_3 = np.array([[0, 1, 1, 0], [0, 0, 0, 0], [0, 0, 1, 1]])
    side_4 = np.array([[0, 0, 0, 0], [0, 1, 1, 0], [0, 0, 1, 1]])
    side_5 = np.array([[0, 1, 1, 0], [1, 1, 1, 1], [0, 0, 1, 1]])
    side_6 = np.array([[0, 1, 1, 0], [0, 0, 1, 1], [1, 1, 1, 1]])
    boundary = [side_1, side_2, side_3, side_4, side_5, side_6]

    check_grid(sd, 3, boundary)


def test_triangle():
    side_1 = np.array([[0, 1], [0, 0]])
    side_2 = np.array([[1, 0], [0, 1]])
    side_3 = np.array([[0, 0], [1, 0]])
    boundary = [side_1, side_2, side_3]

    domain = pp.Domain(polytope=boundary)
    sd = pg.grid_from_domain(domain, mesh_size=0.5, as_mdg=False)

    check_grid(sd, 2, boundary)


def test_concave_pentagon():
    side_1 = np.array([[0, 1], [0, 0]])
    side_2 = np.array([[1, 1], [0, 1]])
    side_3 = np.array([[1, 0.5], [1, 0.5]])
    side_4 = np.array([[0.5, 0], [0.5, 1]])
    side_5 = np.array([[0, 0], [1, 0]])
    boundary = [side_1, side_2, side_3, side_4, side_5]

    domain = pp.Domain(polytope=boundary)
    sd = pg.grid_from_domain(domain, mesh_size=0.5, as_mdg=False)

    check_grid(sd, 2, boundary)


def test_triangle_from_pts():
    pts = np.array([[0, 1, 0], [0, 0, 1]])
    sd = pg.grid_from_boundary_pts(pts, mesh_size=0.5, as_mdg=False)

    side_1 = np.array([[0, 1], [0, 0]])
    side_2 = np.array([[1, 0], [0, 1]])
    side_3 = np.array([[0, 0], [1, 0]])
    boundary = [side_1, side_2, side_3]

    check_grid(sd, 2, boundary)


def test_concave_pentagon_from_pts():
    pts = np.array([[0, 1, 1, 0.5, 0], [0, 0, 1, 0.5, 1]])
    sd = pg.grid_from_boundary_pts(pts, mesh_size=0.5, as_mdg=False)

    side_1 = np.array([[0, 1], [0, 0]])
    side_2 = np.array([[1, 1], [0, 1]])
    side_3 = np.array([[1, 0.5], [1, 0.5]])
    side_4 = np.array([[0.5, 0], [0.5, 1]])
    side_5 = np.array([[0, 0], [1, 0]])
    boundary = [side_1, side_2, side_3, side_4, side_5]

    check_grid(sd, 2, boundary)


def test_unit_cube2(unit_sd_3d):
    # This hardcoded test may fail if gmsh or porepy decides to update their meshing
    # algorithm. However, we keep it as the "canary in a mine" to alert us to changes.

    assert np.isclose(unit_sd_3d.num_cells, 94)
    assert np.isclose(unit_sd_3d.num_faces, 230)
    assert np.isclose(unit_sd_3d.num_nodes, 44)


def test_as_mdg():
    assert isinstance(pg.unit_grid(1, 0.5, as_mdg=True), pg.MixedDimensionalGrid)


@pytest.mark.parametrize("dim", [-1, 4])
@pytest.mark.parametrize("structured", [False, True])
def test_unit_grid_wrong_dim(dim, structured):
    with pytest.raises(ValueError):
        pg.unit_grid(dim, 0.5, structured=structured)


def test_wrong_input_reference_element():
    with pytest.raises(ValueError):
        pg.reference_element(0)


def test_grid_with_fracture():
    fracture = [pp.LineFracture(np.array([[0.25, 0.75], [0.5, 0.5]]))]

    mdg = pg.unit_grid(2, 0.5, fractures=fracture)
    mdg.compute_geometry()

    assert np.isclose(mdg.num_subdomain_cells(), 22)
    assert np.isclose(mdg.num_subdomain_faces(), 39)
    assert np.isclose(mdg.num_subdomain_ridges(), 16)


def test_grid_with_constraint():
    constraint = [pp.LineFracture(np.array([[0.25, 0.75], [0.5, 0.5]]))]

    sd = pg.unit_grid(
        2, 0.5, False, fractures=constraint, constraints=np.arange(len(constraint))
    )

    assert np.isclose(sd.num_cells, 20)
    assert np.isclose(sd.num_faces, 34)
    assert np.isclose(sd.num_nodes, 15)


def test_copy_pygeon_attributes(unit_sd):
    unit_sd.compute_opposite_nodes()
    sd = unit_sd.copy()

    for attr in ["num_ridges", "ridge_peaks", "face_ridges", "opposite_nodes"]:
        assert hasattr(sd, attr)
    for attr in ["num_edges", "edge_tangents", "edge_lengths", "mesh_size"]:
        assert np.all(getattr(sd, attr) == getattr(unit_sd, attr))
    assert np.all(sd.rotation_matrix == unit_sd.rotation_matrix)

    # The copy is independent of the original
    assert sd.edge_lengths is not unit_sd.edge_lengths
    assert sd.history is not unit_sd.history


def test_copy_history(unit_sd):
    assert "Compute geometry" in unit_sd.copy().history

    sd = unit_sd.copy(keep_history=False)
    assert sd.history == []
    assert "Compute geometry" in unit_sd.history

    sd.nodes = 2 * sd.nodes
    sd.compute_geometry()
    assert np.isclose(sd.cell_volumes.sum(), 2**sd.dim)


@pytest.mark.parametrize("num", [93, 99, 105])
def test_structured_number_of_cells(num):
    # 1 / (1 / num) is just below num for these values, and must not be truncated
    sd = pg.unit_grid(1, 1 / num, as_mdg=False)
    assert sd.num_cells == num

    sd = pg.unit_grid(2, 1 / num, as_mdg=False, structured=True)
    assert sd.num_cells == 2 * num**2

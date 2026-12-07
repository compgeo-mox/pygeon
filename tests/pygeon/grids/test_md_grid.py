"""Module contains tests to validate geometrical computations of mixed-dimensional
grid."""


def test_faces_and_ridges(mdg_embedded_frac_2d):
    # Hardcoded tests that indicate changes in gmsh or porepy meshing
    assert mdg_embedded_frac_2d.num_subdomain_faces() == 39
    assert mdg_embedded_frac_2d.num_subdomain_ridges() == 16

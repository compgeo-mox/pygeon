"""PyGeoN: a Python package for Geo-Numerics."""

# isort:skip_file

from pygeon.utils.common_constants import *

from pygeon.grids.grid import Grid
from pygeon.grids.md_grid import MixedDimensionalGrid
from pygeon.grids.mortar_grid import MortarGrid
from pygeon.filters.convert_from_pp import convert_from_pp, as_mdg
from pygeon.grids.polygon_grid import PolygonGrid
from pygeon.grids.octagon import OctagonGrid
from pygeon.grids.voronoi import VoronoiGrid, DualVoronoiGrid
from pygeon.grids.einstein import EinSteinGrid
from pygeon.grids.levelset_remesh import levelset_remesh
from pygeon.grids.create_grid import (
    grid_from_domain,
    grid_from_boundary_pts,
    unit_grid,
    reference_element,
)
from pygeon.grids.refinement import barycentric_split
from pygeon.grids.regularizers import (
    lloyd_regularization,
    graph_laplace_regularization,
    graph_laplace_dual_regularization,
    elasticity_regularization,
)

from pygeon.params.data import constant_tensor, get_cell_data

from pygeon.discretizations.discretization import Discretization, VDiscretization
from pygeon.discretizations.vec_discretization import VecDiscretization
from pygeon.discretizations.mat_discretization import MatDiscretization

from pygeon.discretizations.fem.hcurl import NedelecR0, NedelecF1
from pygeon.discretizations.fem.hdiv import RT0, BDM1, RT1
from pygeon.discretizations.fem.h1 import Lagrange, Lagrange1, Lagrange2
from pygeon.discretizations.fem.l2 import (
    PwPolynomials,
    PwConstants,
    PwLinears,
    PwQuadratics,
)
from pygeon.discretizations.fem.vec_hdiv import VecBDM1, VecRT0, VecRT1
from pygeon.discretizations.fem.vec_h1 import VecLagrange, VecLagrange1, VecLagrange2
from pygeon.discretizations.fem.vec_l2 import (
    VecPwPolynomials,
    VecPwConstants,
    VecPwLinears,
    VecPwQuadratics,
)
from pygeon.discretizations.fem.mat_l2 import (
    MatPwPolynomials,
    MatPwConstants,
    MatPwLinears,
    MatPwQuadratics,
)
from pygeon.discretizations.fem.symmat_l2 import (
    SymMatPwPolynomials,
    SymMatPwConstants,
    SymMatPwLinears,
    SymMatPwQuadratics,
)

from pygeon.discretizations.fem.mat_h1 import MatLagrange1

from pygeon.discretizations.fvm.boundary_conditions import (
    FiniteVolumeBC,
    ElasticityBC,
    FlowBC,
)
from pygeon.discretizations.fvm.fvm_disc import FiniteVolumeDiscretization
from pygeon.discretizations.fvm.tpsa import TPSA
from pygeon.discretizations.fvm.tpfa import TPFA

from pygeon.discretizations.vem.l2 import PwMConstants, PwMLinears
from pygeon.discretizations.vem.hdiv import VRT0, VBDM1
from pygeon.discretizations.vem.h1 import VLagrange1
from pygeon.discretizations.vem.vec_l2 import VecPwMConstants, VecPwMLinears
from pygeon.discretizations.vem.vec_hdiv import VecVRT0
from pygeon.discretizations.vem.vec_h1 import VecVLagrange1
from pygeon.discretizations.vem.mat_l2 import MatPwMConstants

from pygeon.discretizations.bernstein import BernsteinBasis
from pygeon.discretizations.poly_projection import (
    get_PwPolynomials,
    get_PwMonomials,
    proj_to_PwPolynomials,
)

from pygeon.numerics.differentials import grad, curl, div
from pygeon.numerics.innerproducts import (
    cell_mass,
    face_mass,
    ridge_mass,
    peak_mass,
    lumped_cell_mass,
    lumped_face_mass,
    lumped_ridge_mass,
    lumped_peak_mass,
)
from pygeon.numerics.stiffness import cell_stiff, face_stiff, ridge_stiff, peak_stiff
from pygeon.numerics.restrictions import (
    remove_tip_dofs,
    create_restriction,
    restrict_csc_array,
)
from pygeon.numerics.linear_system import LinearSystem
from pygeon.numerics.projections import eval_at_cell_centers
from pygeon.numerics.spanningtree import (
    SpanningTree,
    SpanningWeightedTrees,
    SpanningTreeElasticity,
    SpanningTreeCosserat,
)
from pygeon.numerics.poincare import Poincare
from pygeon.numerics.block_diag_solver import (
    assemble_inverse,
    block_diag_solver,
    block_diag_solver_dense,
    drop_small_entries,
)

import pygeon.utils.bmat as bmat
import pygeon.utils.exact_operators as exact

from pygeon.viz.plot_spanningtree import plot_spanningtree

# Expose the `numerics` subpackage on the top-level `pygeon` package so
# attribute-style access (e.g. `pygeon.numerics`) is available and type
# checkers like mypy can resolve references to `pygeon.numerics`.
from . import numerics

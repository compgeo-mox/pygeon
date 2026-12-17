"""Module for the discretizations of the L2 space."""

import abc
from typing import Any, Callable, Tuple, cast

import numpy as np
import scipy.sparse as sps

import pygeon as pg


class PwMPolynomials(pg.VDiscretization, pg.PwPolynomials):
    r"""
    Parent class of the monomial bases of :math:`\mathbb{P}_k(\Omega) \subset
    L^2(\Omega)`, for a polytopal grid :math:`\Omega \subset \mathbb{R}^d`. The
    monomials of a cell are in the coordinates :math:`(x - c) / d`, with :math:`c` the
    center and :math:`d` the diameter of the cell. The first one is constant and the
    other ones are zero at the center.
    """

    @abc.abstractmethod
    def eval_at_coords(
        self, sd: pg.Grid, coords: np.ndarray, cells: np.ndarray
    ) -> np.ndarray:
        """
        Evaluates the monomials of a cell at each of the given points.

        Args:
            sd (pg.Grid): The grid.
            coords (np.ndarray): The coordinates of the points, of shape
                (3, num_points).
            cells (np.ndarray): The index of the cell for each point.

        Returns:
            np.ndarray: The values, with a row for each monomial and a column for each
            point.
        """

    def compute_subsimplex_points(
        self, sd: pg.Grid
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Computes the nodes of the subsimplices of the simplicial subgrid, i.e. the
        points of the degrees of freedom of :class:`pg.PwLinears`. The values there
        determine a linear function on each subsimplex.

        Args:
            sd (pg.Grid): The grid.

        Returns:
            Tuple[np.ndarray, np.ndarray, np.ndarray]: The points, of shape
            (num_points_per_subsimplex, 3, num_subsimplices), and the cell and the
            signed volume of each subsimplex.
        """
        (cells, faces, ridges), sub_volumes = sd.compute_simplicial_subgrid()

        # The first node is the cell center and the second one is the face center
        points = [sd.cell_centers[:, cells], sd.face_centers[:, faces]]

        # In 2D and 3D, we also have the nodes of the ridge
        match sd.dim:
            case 2:
                # The ridge is the node
                points.append(sd.nodes[:, ridges])
            case 3:
                # The ridge has two nodes
                for i in range(2):
                    node_i = sd.ridge_peaks.indices[sd.ridge_peaks.indptr[ridges] + i]
                    points.append(sd.nodes[:, node_i])

        return np.array(points), cells, sub_volumes

    def compute_monomial_products(self, sd: pg.Grid) -> np.ndarray:
        """
        Computes the integral of the product of each pair of monomials on each cell. The
        products of orthogonal monomials are exactly zero, without round-off.

        Args:
            sd (pg.Grid): The grid.

        Returns:
            np.ndarray: The integrals, of shape (num_monomials, num_monomials,
            num_cells).
        """
        points, cells, sub_volumes = self.compute_subsimplex_points(sd)

        # The values of the monomials at the points of the subsimplices, of shape
        # (n_points_per_subsimplex, n_monomials_per_cell, n_subsimplices)
        vals = np.array([self.eval_at_coords(sd, pts, cells) for pts in points])

        # Get the local mass matrix from the piecewise polynomials
        M_loc = self.assemble_local_mass(sd.dim)

        # Integrate over each subsimplex
        sub_prods = np.einsum("iac,ij,jbc->abc", vals, M_loc, vals, optimize=True)
        sub_prods *= sub_volumes

        # Sum the resulting matrices for each cell
        products = np.zeros((*sub_prods.shape[:-1], sd.num_cells))
        indices = cast(Any, (slice(None), slice(None), cells))  # For mypy
        np.add.at(products, indices, sub_prods)

        # Remove the round-off of the orthogonal monomials, relative to the largest
        # product of the same cell, since the cells can have very different volumes
        max_products = np.max(np.abs(products), axis=(0, 1))
        products[np.abs(products) <= 1e-10 * max_products] = 0

        return products

    def assemble_mass_matrix(
        self, sd: pg.Grid, data: dict | None = None
    ) -> sps.csc_array:
        r"""
        Computes the mass matrix :math:`(\sigma u, v)_\Omega` for
        :math:`u, v \in \mathbb{VP}_k(\Omega)` and :math:`\sigma` a scalar.

        Args:
            sd (pg.Grid): The grid on which to assemble the matrix.
            data (dict | None): Dictionary with possible scaling.

        Returns:
            sps.csc_array: The mass matrix, of shape (ndof, ndof).
        """
        # Scale the local mass matrix of each cell with the weight
        weight = pg.get_cell_data(sd, data, self.keyword, pg.WEIGHT)
        data_IJ = self.compute_monomial_products(sd) * weight

        # Index lists for the degrees of freedom per element
        num_monomials = self.ndof_per_element(sd.dim)
        rows_I = np.tile(np.arange(self.ndof(sd)), num_monomials).reshape(data_IJ.shape)
        cols_J = np.transpose(rows_I, (1, 0, 2))

        M = sps.csc_array((data_IJ.ravel(), (rows_I.ravel(), cols_J.ravel())))
        M.eliminate_zeros()

        return M

    def eval_at_cell_centers(self, sd: pg.Grid) -> sps.csc_array:
        """
        Assembles the matrix for evaluating the discretization at the cell centers,
        where only the first monomial is not zero.

        Args:
            sd (pg.Grid): The grid.

        Returns:
            sps.csc_array: The evaluation matrix.
        """
        cells = np.arange(sd.num_cells)
        first_monomial = self.eval_at_coords(sd, sd.cell_centers, cells)[0]

        return sps.diags_array(
            first_monomial, offsets=0, shape=(sd.num_cells, self.ndof(sd))
        ).tocsc()


class PwMConstants(PwMPolynomials, pg.PwConstants):
    r"""
    Class implementing the monomial basis for the constants :math:`\mathbb{P}_0(\Omega)
    \subset L^2(\Omega)`, for a polytopal grid :math:`\Omega \subset \mathbb{R}^d`.

    Each degree of freedom is the integral over the cell, as in :class:`pg.PwConstants`,
    so that the monomial of a cell is the inverse of its volume. The two spaces coincide
    except that this one relates to the monomial P1 instead of the barycentric P1 when
    projecting to a higher order.
    """

    def eval_at_coords(
        self, sd: pg.Grid, _coords: np.ndarray, cells: np.ndarray
    ) -> np.ndarray:
        """
        Evaluates the monomial of a cell at each of the given points, that is the
        inverse of the cell volume.

        Args:
            sd (pg.Grid): The grid.
            coords (np.ndarray): The coordinates of the points, of shape
                (3, num_points).
            cells (np.ndarray): The index of the cell for each point.

        Returns:
            np.ndarray: The values, of shape (1, num_points).
        """
        return 1 / sd.cell_volumes[None, cells]

    def compute_monomial_products(self, sd: pg.Grid) -> np.ndarray:
        """
        Computes the integral of the square of the monomial on each cell, that is the
        inverse of the cell volume.

        Args:
            sd (pg.Grid): The grid.

        Returns:
            np.ndarray: The integrals, of shape (1, 1, num_cells).
        """
        return 1 / sd.cell_volumes[None, None, :]

    def proj_to_higher_PwPolynomials(self, sd: pg.Grid) -> sps.csc_array:
        r"""
        Projects from P0 to P1 monomials. The projection operator :math:`\Pi` takes a
        function from :class:`pg.PwMConstants` and maps it to a piecewise linear
        function in :class:`pg.PwMLinears`.

        Args:
            sd (pg.Grid): The grid.

        Returns:
            sps.csc_array: The projection matrix.
        """
        inc = self.eval_at_cell_centers(sd)
        range_discr = self.get_PwPolynomials(self.poly_order + 1, self.tensor_order)()
        return sps.csc_array(inc, shape=(range_discr.ndof(sd), self.ndof(sd)))


class PwMLinears(PwMPolynomials, pg.PwLinears):
    r"""
    Class implementing the monomial basis for the linears :math:`\mathbb{P}_1(\Omega)
    \subset L^2(\Omega)`, for a polytopal grid :math:`\Omega \subset \mathbb{R}^d`.
    """

    def eval_at_coords(
        self, sd: pg.Grid, coords: np.ndarray, cells: np.ndarray
    ) -> np.ndarray:
        r"""
        Evaluates the monomials of a cell at each of the given points, that is 1 and the
        components of :math:`(x - c) / d`, with :math:`c` the center and :math:`d` the
        diameter of the cell.

        Args:
            sd (pg.Grid): The grid.
            coords (np.ndarray): The coordinates of the points, of shape
                (3, num_points).
            cells (np.ndarray): The index of the cell for each point.

        Returns:
            np.ndarray: The values, with a row for each monomial and a column for each
            point.
        """
        linears = sd.rotation_matrix @ (coords - sd.cell_centers[:, cells])
        linears /= sd.cell_diameters()[cells]

        return np.vstack((np.ones(cells.size), linears))

    def interpolate(
        self, sd: pg.Grid, func: Callable[[np.ndarray], np.ndarray]
    ) -> np.ndarray:
        """
        Interpolates a function onto the monomials by interpolating the function onto
        the virtual nodal space and projecting.

        Args:
            sd (pg.Grid): The grid.
            func (Callable): A function that returns the function values at coordinates.

        Returns:
            np.ndarray: The values of the degrees of freedom.
        """
        VL1 = pg.VLagrange1()
        interp = VL1.interpolate(sd, func)
        proj = VL1.proj_to_PwPolynomials(sd)

        return proj @ interp

    def proj_to_lower_PwPolynomials(self, sd: pg.Grid) -> sps.csc_array:
        r"""
        Construct the matrix for projecting a piecewise linear function to a piecewise
        constant function. The projection operator :math:`\Pi` takes a function from
        :class:`pg.PwLinears` and maps it to a piecewise polynomial function
        of lower order in :class:`pg.PwMConstants`.

        Args:
            sd (pg.Grid): The grid on which to construct the matrix.

        Returns:
            sps.csc_array: The matrix representing the projection.
        """

        return sps.diags_array(
            sd.cell_volumes, offsets=0, shape=(sd.num_cells, self.ndof(sd))
        ).tocsc()

    def assemble_broken_grad_matrix(self, sd: pg.Grid) -> sps.csc_array:
        r"""
        Assembles the broken (element-wise) gradient matrix for the given grid.
        This operator maps to the vector-valued piecewise constant monomials
        :class:`pg.VecPwMConstants` from :math:`u \in \mathbb{P}_1(\Omega)`
        and is used for computing :math:`\nabla_h u` element-wise.

        Args:
            sd (pg.Grid): The grid.

        Returns:
            sps.csc_array: The assembled broken gradient matrix.
        """
        diagonal = np.tile(sd.cell_volumes / sd.cell_diameters(), sd.dim)
        range_discr = self.get_broken_grad_discr()()
        return sps.diags_array(
            diagonal, offsets=sd.num_cells, shape=(range_discr.ndof(sd), self.ndof(sd))
        ).tocsc()


class PwMQuadratics(PwMPolynomials, pg.PwQuadratics):
    r"""
    Class implementing the monomial basis for the quadratics :math:`\mathbb{P}_2(\Omega)
    \subset L^2(\Omega)`, for a polytopal grid :math:`\Omega \subset \mathbb{R}^d`.

    The monomials of :class:`pg.PwMLinears` are followed by the products of two
    coordinates, i.e. :math:`x^2, xy, y^2` in 2D.
    """

    def eval_at_coords(
        self, sd: pg.Grid, coords: np.ndarray, cells: np.ndarray
    ) -> np.ndarray:
        """
        Evaluates the monomials of a cell at each of the given points, that is the ones
        of :meth:`pg.PwMLinears.eval_at_coords` followed by the products of two
        coordinates.

        Args:
            sd (pg.Grid): The grid.
            coords (np.ndarray): The coordinates of the points, of shape
                (3, num_points).
            cells (np.ndarray): The index of the cell for each point.

        Returns:
            np.ndarray: The values, with a row for each monomial and a column for each
            point.
        """
        linears = pg.PwMLinears(self.keyword).eval_at_coords(sd, coords, cells)

        # The quadratic monomials are the products of these two coordinates
        first, second = np.triu_indices(sd.dim)
        quadratics = linears[1 + first] * linears[1 + second]

        return np.vstack((linears, quadratics))

    def compute_subsimplex_points(
        self, sd: pg.Grid
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Computes the nodes of the subsimplices, followed by the midpoints of their
        edges.

        Args:
            sd (pg.Grid): The grid.

        Returns:
            Tuple[np.ndarray, np.ndarray, np.ndarray]: The points, of shape
            (num_points_per_subsimplex, 3, num_subsimplices), and the cell and the
            signed volume of each subsimplex.
        """
        nodes, cells, sub_volumes = super().compute_subsimplex_points(sd)
        first, second = self.get_local_edge_nodes(sd.dim).T
        midpoints = (nodes[first] + nodes[second]) / 2

        return np.concatenate((nodes, midpoints)), cells, sub_volumes

    def interpolate(
        self, sd: pg.Grid, func: Callable[[np.ndarray], np.ndarray]
    ) -> np.ndarray:
        """
        Interpolates a function onto the monomials, by the L2 projection on each cell of
        its quadratic interpolant on the simplicial subgrid.

        Args:
            sd (pg.Grid): The grid.
            func (Callable): A function that returns the function values at coordinates.

        Returns:
            np.ndarray: The values of the degrees of freedom.
        """
        points, cells, sub_volumes = self.compute_subsimplex_points(sd)
        vals = np.array([self.eval_at_coords(sd, pts, cells) for pts in points])
        func_vals = np.array([self.eval_func_at_coords(func, pts) for pts in points])

        # The products of the function with the monomials on each subsimplex, summed on
        # each cell, of shape (num_monomials, num_cells)
        M_loc = self.assemble_local_mass(sd.dim)
        sub_prods = np.einsum("iac,ij,jc->ac", vals, M_loc, func_vals, optimize=True)
        sub_prods *= sub_volumes
        rhs = np.array([np.bincount(cells, row, sd.num_cells) for row in sub_prods])

        # Solve the local system of each cell
        lhs = np.moveaxis(self.compute_monomial_products(sd), -1, 0)
        coeffs = np.linalg.solve(lhs, rhs.T[:, :, None])

        return coeffs[:, :, 0].ravel(order="F")

    def proj_to_lower_PwPolynomials(self, sd: pg.Grid) -> sps.csc_array:
        r"""
        Construct the matrix for the L2 projection of a piecewise quadratic function to
        a piecewise linear function in :class:`pg.PwMLinears`.

        Args:
            sd (pg.Grid): The grid on which to construct the matrix.

        Returns:
            sps.csc_array: The matrix representing the projection.
        """
        # The linear monomials are the first ones
        products = np.moveaxis(self.compute_monomial_products(sd), -1, 0)
        products = products[:, : sd.dim + 1]
        proj = np.linalg.solve(products[:, :, : sd.dim + 1], products)

        # Move the cells from the first to the last axis
        data_IJ = np.moveaxis(proj, 0, -1)
        num_linears, num_monomials, num_cells = data_IJ.shape
        cells = np.arange(num_cells)
        rows_I = cells + num_cells * np.arange(num_linears)[:, None, None]
        cols_J = cells + num_cells * np.arange(num_monomials)[:, None]

        rows_I = np.broadcast_to(rows_I, data_IJ.shape)
        cols_J = np.broadcast_to(cols_J, data_IJ.shape)

        Pi = sps.csc_array((data_IJ.ravel(), (rows_I.ravel(), cols_J.ravel())))

        return pg.drop_small_entries(Pi)

    def assemble_broken_grad_matrix(self, sd: pg.Grid) -> sps.csc_array:
        r"""
        Assembles the broken (element-wise) gradient matrix for the given grid.
        This operator maps to the vector-valued piecewise linear monomials
        :class:`pg.VecPwMLinears` from :math:`u \in \mathbb{P}_2(\Omega)`
        and is used for computing :math:`\nabla_h u` element-wise.

        Args:
            sd (pg.Grid): The grid.

        Returns:
            sps.csc_array: The assembled broken gradient matrix.
        """
        # The derivatives of the monomials, the same on every cell, of shape
        # (component, linear monomial, monomial)
        num_monomials = self.ndof_per_element(sd.dim)
        derivatives = np.zeros((sd.dim, sd.dim + 1, num_monomials))

        # The derivative of each coordinate is the constant one
        components = np.arange(sd.dim)
        derivatives[components, 0, 1 + components] = 1

        # The derivative of a product in one coordinate is the other one, and the two
        # contributions are summed if they are the same
        first, second = np.triu_indices(sd.dim)
        quadratics = np.arange(sd.dim + 1, num_monomials)
        derivatives[first, 1 + second, quadratics] += 1
        derivatives[second, 1 + first, quadratics] += 1

        local_grad = derivatives.reshape((-1, num_monomials))
        return sps.kron(local_grad, sps.diags_array(1 / sd.cell_diameters())).tocsc()

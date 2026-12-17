"""The Bernstein basis on the reference simplex and its change to the Lagrange basis."""

from itertools import combinations, product
from math import factorial

import numpy as np

# The factorials of an array of integers, as floats
factorials = np.vectorize(factorial, otypes=[float])


class BernsteinBasis:
    r"""
    The Bernstein polynomials :math:`B^k_\alpha = k! / \alpha! \, \lambda^\alpha`, for
    the multi-indices :math:`\alpha \in \mathbb{N}^{d + 1}` with :math:`|\alpha| = k`,
    on a d-simplex in the barycentric coordinates :math:`\lambda`. Their mass matrix
    has a closed form from the exact integral of the products of barycentric
    coordinates of Vermolen and Segal (2018), and their derivatives in the barycentric
    coordinates are again Bernstein polynomials, see Kirby (2011) and Ainsworth,
    Andriamaro, and Davydov (2011).

    The Lagrange basis of the points :math:`\alpha / k`, of the same multi-indices, is
    related to them by the Bernstein--Vandermonde matrix, so that the operators of the
    Lagrange basis follow from the ones of the Bernstein basis, e.g. the mass matrix
    :math:`V^{-\top} M V^{-1}`. The matrices are small, so that they are computed
    at each call.
    """

    def __init__(self, dim: int, order: int) -> None:
        """
        Initialize the basis.

        Args:
            dim (int): The dimension of the simplex.
            order (int): The polynomial order k.
        """
        self.dim = dim
        self.order = order
        self.multi_indices = self.compute_multi_indices()

    def compute_multi_indices(self) -> np.ndarray:
        r"""
        The multi-indices :math:`\alpha \in \mathbb{N}^{d + 1}` with
        :math:`|\alpha| = k`, ordered by the subsimplex that contains the point
        :math:`\alpha / k`, i.e. the vertices with :math:`\alpha_i > 0`: first by its
        dimension (vertices, edges, faces, interior), then by its vertices in
        lexicographic order, and within the subsimplex by :math:`\alpha` in decreasing
        lexicographic order, from the point closest to its vertex of lowest index.

        Returns:
            np.ndarray: The multi-indices, one per row.

        Example:
            On a triangle, the order 1 gives the vertices, and the order 2 the
            vertices and then the midpoints of the edges. Each row gives the
            point :math:`\lambda = \alpha / k`, with the coordinates
            :math:`\sum_i (\alpha_i / k) \, x_i`, and the Bernstein polynomial
            :math:`B^k_\alpha`: for the order 2, :math:`\lambda_0^2` at the vertex
            :math:`x_0` for [2, 0, 0], and :math:`2 \lambda_0 \lambda_1` at the
            midpoint of the edge :math:`x_0 x_1` for [1, 1, 0]::

                >>> BernsteinBasis(2, 1).compute_multi_indices()
                array([[1, 0, 0],
                       [0, 1, 0],
                       [0, 0, 1]])
                >>> BernsteinBasis(2, 2).compute_multi_indices()
                array([[2, 0, 0],
                       [0, 2, 0],
                       [0, 0, 2],
                       [1, 1, 0],
                       [1, 0, 1],
                       [0, 1, 1]])
        """
        # The order 0 has the only multi-index zero, on no vertex
        if self.order == 0:
            return np.zeros((1, self.dim + 1), dtype=int)

        alphas = []
        # The subsimplices by dimension: the vertices, the edges, the faces, and the
        # interior, each one given by its vertices in lexicographic order
        for sub_dim in range(self.dim + 1):
            for vertices in combinations(range(self.dim + 1), sub_dim + 1):
                # The values of alpha on these vertices, all positive and with sum k,
                # in decreasing lexicographic order
                for values in product(range(self.order, 0, -1), repeat=sub_dim + 1):
                    if sum(values) == self.order:
                        alpha = np.zeros(self.dim + 1, dtype=int)
                        alpha[list(vertices)] = values
                        alphas.append(alpha)

        return np.array(alphas)

    def lagrange_points(self) -> np.ndarray:
        r"""
        The points of the Lagrange degrees of freedom in barycentric coordinates, one
        per column,

        .. math::

            \lambda_\alpha = \frac{\alpha}{k},

        and the barycenter :math:`\lambda_i = 1 / (d + 1)` for k = 0.

        Returns:
            np.ndarray: The points.
        """
        if self.order == 0:
            return np.full((self.dim + 1, 1), 1 / (self.dim + 1))
        return self.multi_indices.T / self.order

    def multinomial_coeffs(self) -> np.ndarray:
        r"""
        The multinomial coefficients of the multi-indices,

        .. math::

            \binom{k}{\alpha} = \frac{k!}{\alpha!} = \frac{k!}{\prod_i \alpha_i!}.

        Returns:
            np.ndarray: The coefficients, one per multi-index.
        """
        alpha_factorials = np.prod(factorials(self.multi_indices), axis=1)
        return factorial(self.order) / alpha_factorials

    def eval_at_pts(self, points: np.ndarray) -> np.ndarray:
        r"""
        Evaluates the Bernstein polynomials at the points given in barycentric
        coordinates,

        .. math::

            B^k_\alpha(\lambda) = \frac{k!}{\alpha!} \prod_{i = 0}^d
            \lambda_i^{\alpha_i}.

        Args:
            points (np.ndarray): The barycentric coordinates of the points, one
                point per column.

        Returns:
            np.ndarray: The values, one row per point and one column per polynomial.
        """
        alphas = self.multi_indices
        # The powers lambda_i^alpha_i of each point (rows) for each multi-index
        # (columns), multiplied over the barycentric coordinates
        powers = points.T[:, None, :] ** alphas
        return self.multinomial_coeffs() * np.prod(powers, axis=2)

    def to_lagrange(self) -> np.ndarray:
        r"""
        The Bernstein--Vandermonde matrix, of the values of the Bernstein polynomials
        at the Lagrange points,

        .. math::

            V_{\beta \alpha} = B^k_\alpha(\lambda_\beta):

        it maps the Bernstein coefficients :math:`c` of a polynomial to its values
        :math:`u = V c` at these points, i.e. its Lagrange coefficients.

        Returns:
            np.ndarray: The matrix, one row per point and one column per polynomial.
        """
        return self.eval_at_pts(self.lagrange_points())

    def to_bernstein(self) -> np.ndarray:
        r"""
        The inverse of the Bernstein--Vandermonde matrix, which maps the Lagrange
        coefficients :math:`u` of a polynomial to its Bernstein coefficients
        :math:`c = V^{-1} u`.

        Returns:
            np.ndarray: The matrix.
        """
        return np.linalg.inv(self.to_lagrange())

    def eval_lagrange(self, points: np.ndarray) -> np.ndarray:
        r"""
        Evaluates the Lagrange basis, of the points of :meth:`lagrange_points`, at the
        points given in barycentric coordinates, through the Bernstein coefficients
        of its polynomials,

        .. math::

            B^k(\lambda) V^{-1}.

        Args:
            points (np.ndarray): The barycentric coordinates of the points, one
                point per column.

        Returns:
            np.ndarray: The values, one row per point and one column per polynomial
            of the Lagrange basis.
        """
        return self.eval_at_pts(points) @ self.to_bernstein()

    def assemble_inner_product(self, other: "BernsteinBasis") -> np.ndarray:
        r"""
        The inner products on a d-simplex S with measure 1, with the test functions
        :math:`B^m_\alpha` of this basis, of order m, in the rows and the trial
        functions :math:`B^n_\beta` of other, of order n, in the columns. The product
        of two Bernstein polynomials is a monomial,
        :math:`B^m_\alpha B^n_\beta = m! / \alpha! \, n! / \beta! \,
        \lambda^{\alpha + \beta}`, with the exact integral
        :math:`\int_S \lambda^\gamma = d! \, \gamma! / (d + |\gamma|)!` of Vermolen
        and Segal (2018), which gives

        .. math::

            M_{\alpha \beta} = \int_S B^m_\alpha B^n_\beta
            = \frac{m! \, n!}{\alpha! \, \beta!}
            \frac{d! \, (\alpha + \beta)!}{(d + m + n)!}.

        Args:
            other (BernsteinBasis): The basis of the trial functions, of the same
                dimension.

        Returns:
            np.ndarray: The matrix.
        """
        alphas, betas = self.multi_indices, other.multi_indices

        # The exponents alpha + beta of all the pairs, (rows, columns, d + 1), and the
        # integrals of the monomials with them
        sums = alphas[:, None, :] + betas
        integrals = np.prod(factorials(sums), axis=2) * factorial(self.dim)
        integrals /= factorial(self.dim + self.order + other.order)

        coeffs = np.outer(self.multinomial_coeffs(), other.multinomial_coeffs())
        return coeffs * integrals

    def assemble_mass_matrix(self) -> np.ndarray:
        """
        The mass matrix of this basis on a simplex with measure 1, i.e. the inner
        product of :meth:`assemble_inner_product` with itself.

        Returns:
            np.ndarray: The matrix.
        """
        return self.assemble_inner_product(self)

    def assemble_l2_projection(self, other: "BernsteinBasis") -> np.ndarray:
        r"""
        The L2 projection of the polynomials of other onto the span of this basis, in
        the Bernstein coefficients: the projection p of u solves
        :math:`(p, q)_S = (u, q)_S` for all q in the span of this basis, i.e.

        .. math::

            M_{ss} c_p = M_{so} c_u,

        with the mass matrix :math:`M_{ss}` of this basis and the inner products
        :math:`M_{so}` between this basis and other, see
        :meth:`assemble_inner_product`. Both scale with the measure of the simplex, so
        that the projection is the same on every simplex.

        Args:
            other (BernsteinBasis): The basis of the polynomials to project, of the
                same dimension.

        Returns:
            np.ndarray: The matrix from the Bernstein coefficients of other to the
            ones of this basis.
        """
        return np.linalg.solve(
            self.assemble_mass_matrix(), self.assemble_inner_product(other)
        )

    def assemble_partial_derivatives(self) -> list[np.ndarray]:
        r"""
        The partial derivatives with respect to the barycentric coordinates
        :math:`\lambda_i`, regarded as independent variables, from this basis to the
        one of order k - 1:
        :math:`\partial_{\lambda_i} B^k_{\beta + e_i} = k B^{k-1}_\beta`, and zero
        for the polynomials with :math:`\alpha_i = 0`, i.e. the matrices

        .. math::

            (D_i)_{\beta \alpha} =
            \begin{cases}
                k & \text{if } \alpha = \beta + e_i, \\
                0 & \text{otherwise},
            \end{cases}

        so that the gradient on a cell is
        :math:`\nabla u = \sum_i (D_i c) \, \nabla \lambda_i`, for the Bernstein
        coefficients :math:`c` of u.

        Returns:
            list[np.ndarray]: One matrix per barycentric coordinate, with one nonzero
            entry per row.
        """
        low = BernsteinBasis(self.dim, self.order - 1)

        # The differences alpha - beta of all the pairs, (rows beta, columns alpha,
        # d + 1): the derivative in lambda_i is k where the difference is e_i
        diffs = self.multi_indices - low.multi_indices[:, None, :]
        units = np.eye(self.dim + 1, dtype=int)
        return [self.order * np.all(diffs == unit, axis=2) for unit in units]

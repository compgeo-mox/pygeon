"""Module for the discretizations of the matrix L2 space."""

import pygeon as pg


class MatPwMConstants(pg.VDiscretization, pg.MatPwConstants):
    """
    A class representing the discretization using matrix piecewise constant functions.
    """

    dims = (1, 2, 3)
    """Dimensions of the grids on which the discretization is defined"""

    def __init__(self, keyword: str = pg.UNITARY_DATA) -> None:
        """
        Initialize the matrix discretization class.
        The base discretization class is pg.VecPwMConstants.

        Args:
            keyword (str): The keyword for the matrix discretization class.
                Defaults to pg.UNITARY_DATA.
        """
        super().__init__(keyword)
        self.base_discr = pg.VecPwMConstants(keyword)

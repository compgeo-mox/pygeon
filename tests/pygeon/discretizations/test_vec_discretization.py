"""Module contains the tests of the vector discretization base class."""

import pytest

import pygeon as pg


@pytest.mark.parametrize(
    "method", ["assemble_broken_div_matrix", "assemble_broken_curl_matrix"]
)
def test_broken_operators_of_matrix_valued(method, unit_sd_2d):
    with pytest.raises(NotImplementedError, match="MatPwLinears has tensor order 2"):
        getattr(pg.MatPwLinears(), method)(unit_sd_2d)

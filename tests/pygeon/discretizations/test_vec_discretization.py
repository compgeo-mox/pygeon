"""Module contains the tests of the vector discretization base class."""

import pytest

import pygeon as pg


@pytest.mark.parametrize(
    "method", ["assemble_broken_div_matrix", "assemble_broken_curl_matrix"]
)
def test_broken_div_and_curl_not_implemented_for_matrix_valued(method, unit_sd_2d):
    with pytest.raises(NotImplementedError):
        getattr(pg.MatPwLinears(), method)(unit_sd_2d)

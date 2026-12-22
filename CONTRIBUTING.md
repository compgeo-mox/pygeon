# Contributing to PyGeoN

## Structure of the tests

The folder `tests/pygeon` mirrors the structure of `src/pygeon`: every source file
has its own tests, which test the features of that file and only those.

- A source file `src/pygeon/a/b.py` is tested in `tests/pygeon/a/test_b.py`, e.g.
  `src/pygeon/grids/voronoi.py` in `tests/pygeon/grids/test_voronoi.py`.
- A source file that defines several discretizations is tested in a folder
  `tests/pygeon/a/b/`, with one test file per class and, if needed, one for their
  common features, e.g. `src/pygeon/discretizations/fem/h1.py` in
  `tests/pygeon/discretizations/fem/h1/`, with `test_h1.py`, `test_lagrange1.py` and
  `test_lagrange2.py`.
- The `__init__.py` files and `utils/common_constants.py` have nothing to test, and so
  no tests.

The tests that combine several source files are outside `tests/pygeon`: in
`tests/consistency`, which check the properties shared by all the discretizations, with
one file per property and an explicit skip for the discretizations where a property
does not hold, in `tests/patch_tests`, which solve a PDE and check that the
exact solution is recovered if it is in the discrete space, and in `tests/tutorials`.

The structure is checked by `tests/test_structure.py`, which lists the current
exceptions.

## Use of AI tools

AI coding assistants may help, but whoever contributes remains fully responsible for
the submitted work: they understand every change, verify that it is correct and test
it. The use of AI tools is disclosed in the pull request.

"""Automatic property tests for every registered node (patina/testing/properties.py).

A node added to patina/tex/nodes/ gets every applicable check without editing
this file. Run one node's checks with ``-k <name>``, e.g. ``-k "perlin"``.
A polymorphic node runs once per tested resolution (``levels[Gray]``, ``levels[Color]``;
see ``NodeDecl.test_resolutions``). Hidden internal nodes (the layer stack's ``stack_*``) are
checked too.
"""

import pytest

from patina.core.evaluator import Evaluator
from patina.core.registry import get_registry
from patina.testing import properties as P

CASES = dict(P.cases(get_registry()))
NAMES = list(CASES)


@pytest.fixture(scope="module")
def ev(gpu_device):
    return Evaluator(gpu_device)


@pytest.fixture(scope="module")
def fresh_hashes():
    return P.fresh_process_hashes(NAMES)


def _decl(name, check):
    d = CASES[name]
    ok, why = P.applicable(d, check)
    if not ok:
        pytest.skip(why)
    return d


@pytest.mark.parametrize("name", NAMES)
def test_lint(name):
    P.check_lint(_decl(name, "lint"))


@pytest.mark.parametrize("name", NAMES)
def test_param_echo(name, gpu_device):
    P.check_param_echo(_decl(name, "param_echo"), gpu_device)


@pytest.mark.parametrize("name", NAMES)
def test_reference(name, ev):
    P.check_reference(_decl(name, "reference"), ev)


@pytest.mark.parametrize("name", NAMES)
def test_seam(name, ev):
    P.check_seam(_decl(name, "seam"), ev)


@pytest.mark.parametrize("name", NAMES)
def test_roll(name, ev):
    P.check_roll(_decl(name, "roll"), ev)


@pytest.mark.parametrize("name", NAMES)
def test_determinism(name, ev):
    P.check_determinism(_decl(name, "determinism"), ev)


@pytest.mark.parametrize("name", NAMES)
def test_fresh_process(name, ev, fresh_hashes):
    P.check_fresh_process(_decl(name, "fresh_process"), ev, fresh_hashes)


@pytest.mark.parametrize("name", NAMES)
def test_ranges(name, ev):
    P.check_ranges(_decl(name, "ranges"), ev)


@pytest.mark.parametrize("name", NAMES)
def test_resolution(name, ev):
    P.check_resolution(_decl(name, "resolution"), ev)

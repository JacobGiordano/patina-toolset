"""With pytest-xdist, a process abort (like a wgpu submit-time panic) fails one test, not the run."""


def test_abort_fails_one_test_only(pytester):
    pytester.makepyfile(
        test_inner="""
import os

def test_ok():
    assert True

def test_abort():
    os.abort()  # stands in for a SIGABRT from queue.submit (internals 3.5)

def test_ok_after():
    assert True
""")
    r = pytester.runpytest_subprocess("-n", "2", "-p", "no:cacheprovider")
    r.assert_outcomes(passed=2, failed=1)

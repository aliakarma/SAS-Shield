"""The environment must match the one every result was recorded in.

pandapower's power flow compiles its kernels with numba whenever numba can be imported,
and the numba kernels sum in a different order from the plain ones. Every recorded
episode ran with numba 0.64.0, so without it the bit-exact episode re-runs in
test_reproduction.py fail in the last bits of dispatch_efficiency and the hazard
severities. This test names that cause directly, so a missing numba is reported as an
environment fault and not as a reproduction failure.
"""
import importlib


def test_numba_matches_the_recorded_environment():
    try:
        numba = importlib.import_module("numba")
    except ImportError:
        raise AssertionError(
            "numba is not installed. Every recorded episode ran pandapower with numba "
            "0.64.0. Install environment/requirements-revision.hashed.lock.")
    assert numba.__version__ == "0.64.0", (
        "numba %s is installed, the recorded runs used 0.64.0" % numba.__version__)


def test_pandapower_uses_numba_kernels():
    # The flag the Newton-Raphson solver of pandapower 3.5.4 reads before choosing its
    # kernels (pandapower/pf/run_newton_raphson_pf.py).
    import pandapower.pf.run_newton_raphson_pf as nr
    assert nr.numba_installed, \
        "pandapower cannot load numba, so it would use the plain power-flow kernels"

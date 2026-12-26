"""Importable Python twin of the native parity mock (see
tests/test_native_python_parity.py). Lives in the installed package so a
``local:!process_bigraph.tests._parity_doubler._Doubler`` process address
resolves under the document import-permission guard.
"""
from process_bigraph.composite import Process


class _Doubler(Process):
    """y := x * 2, with x bound from a feedback store.

    ``out_type`` (a class attribute) sets the writer-port type, which in turn
    sets the store's apply-mode: ``overwrite[integer]`` for the parity case,
    ``integer`` (additive default) for the divergence case.
    """
    config_schema = {}
    out_type = 'overwrite[integer]'

    def inputs(self):
        return {'x': 'integer'}

    def outputs(self):
        return {'y': self.out_type}

    def update(self, state, interval):
        return {'y': state['x'] * 2}

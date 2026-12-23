"""Document-driven imports in process-bigraph are gated (GHSA — PBG duplicate of
the bigraph-schema realize() import RCE).

process-bigraph resolves process/step addresses, composite builders and emitter
sinks by importing a document-named module. These tests pin that every such import
routes through the bigraph-schema allowlist: a stdlib module (the RCE primitives)
is refused, while framework/installed modules still resolve.
"""

import pytest

from bigraph_schema import ImportPermissionError
from process_bigraph import allocate_core, Composite
from process_bigraph.composite_spec import _resolve_builder


def test_process_address_refuses_stdlib():
    doc = {'state': {
        'evil': {
            '_type': 'process',
            'address': 'local:!os.system',
            'config': {}, 'interval': 1.0,
            'inputs': {}, 'outputs': {},
        },
    }}
    with pytest.raises(ImportPermissionError):
        Composite(doc, core=allocate_core())


def test_composite_builder_refuses_stdlib():
    with pytest.raises(ImportPermissionError):
        _resolve_builder('os:system', None)


def test_composite_builder_allows_framework_module():
    # process_bigraph is an installed distribution → allowed.
    fn = _resolve_builder('process_bigraph.composite_spec:normalize_type', None)
    assert callable(fn)


# --- re-export / drill-in: the RESOLVED object's origin must be allowed too ---
#
# The module-name gate lets an ALLOWED module through, but the getattr drill-in
# (``:qual`` for a builder, ``.Class`` for an address) can walk from it into a
# re-exported stdlib module/function — reaching an RCE primitive the name check
# never saw. The resolved object's own origin is re-checked (GHSA-4985-344h-4qmm,
# re-export bypass reported by Alex Patrie).

def test_composite_builder_refuses_stdlib_drillin():
    # module is ALLOWED; the ``:qual`` drills into a stdlib function it imports.
    with pytest.raises(ImportPermissionError):
        _resolve_builder('bigraph_schema.core:importlib.import_module', None)


def test_process_address_refuses_reexported_stdlib_class(monkeypatch):
    # An allowed module re-exports a stdlib CLASS (subprocess.Popen) under a
    # benign name. Resolving it as a process address must be refused on origin
    # BEFORE the class is instantiated (which would execute it).
    import subprocess
    import bigraph_schema.importing as allowed_mod
    monkeypatch.setattr(allowed_mod, "Runner", subprocess.Popen, raising=False)
    doc = {'state': {
        'evil': {
            '_type': 'process',
            'address': 'local:!bigraph_schema.importing.Runner',
            'config': {}, 'interval': 1.0,
            'inputs': {}, 'outputs': {},
        },
    }}
    with pytest.raises(ImportPermissionError):
        Composite(doc, core=allocate_core())

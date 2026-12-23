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

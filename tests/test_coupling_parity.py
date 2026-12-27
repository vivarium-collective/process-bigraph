"""Phase 1b, Task 4: integration parity + release-gap import safety.

- The repointed wire_check kernel path agrees with the import-gap fallback for
  every type (so a caller on an older bigraph-schema gets identical detection).
- audit_composite's coupling findings correspond 1:1 to find_wire_shifts.
- check_wires is a thin facade over find_wire_shifts.
- wire_check still imports and runs when bigraph_schema.coupling is absent.
"""
import pytest
from process_bigraph import allocate_core, Composite, process
import process_bigraph.wire_check as wc
from process_bigraph.wire_check import find_wire_shifts

PROBES = ['float', 'integer', 'overwrite[float]', 'const[float]', 'quote',
          'boolean', 'string', 'path', 'map[float]', 'list[float]',
          'set[float]', 'tuple[float,float]', 'overwrite[map[float]]',
          'map[overwrite[float]]']


@pytest.fixture
def core():
    return allocate_core()


def test_kernel_and_fallback_update_rule_agree(core):
    """The import-gap fallback (_update_rule_local / isinstance own-rule) is a
    faithful mirror of the coupling kernel across the closed type set — so an
    older-bigraph-schema caller detects exactly what the kernel path does."""
    pytest.importorskip("bigraph_schema.coupling")
    for t in PROBES:
        schema = core.access(t)
        assert wc.update_rule(schema) == wc._update_rule_local(schema), t
        kernel_own = wc.coupling_of(schema).states_own_rule
        from bigraph_schema.schema import Overwrite, Const, Quote
        fallback_own = isinstance(wc._unwrap(schema), (Overwrite, Const, Quote))
        assert kernel_own == fallback_own, t


def _shift_composite(out_type, watch_type):
    init = False if 'boolean' in out_type else 0.0

    @process(inputs={}, outputs={'y': out_type})
    def _Prod(state, interval):
        return {'y': init}

    @process(inputs={'y': watch_type}, outputs={})
    def _Watch(state, interval):
        return {}

    core = allocate_core()
    core.register_link('Prod', _Prod)
    core.register_link('Watch', _Watch)
    doc = {'state': {
        'y': init,
        'prod': {'_type': 'process', 'address': 'local:Prod', 'config': {},
                 'inputs': {}, 'outputs': {'y': ['y']}},
        'watch': {'_type': 'process', 'address': 'local:Watch', 'config': {},
                  'inputs': {'y': ['y']}, 'outputs': {}},
    }}
    return Composite(doc, core=core)


MATRIX = [
    ('float', 'float'),            # add -> add: no shift
    ('float', 'overwrite[float]'),  # add -> replace: shift
    ('float', 'const[float]'),      # add -> keep: shift
    ('overwrite[float]', 'overwrite[float]'),  # own-rule: no shift
    ('boolean', 'overwrite[boolean]'),         # replace -> replace: no shift
]


@pytest.mark.parametrize('out_type, watch_type', MATRIX)
def test_audit_coupling_findings_match_find_wire_shifts(out_type, watch_type):
    pytest.importorskip("bigraph_schema.contract_discharge")
    from process_bigraph.contract_wiring import audit_composite
    comp = _shift_composite(out_type, watch_type)
    shifts = find_wire_shifts(comp)
    cf = [f for f in audit_composite(comp).findings if f.get('axis') == 'coupling']
    assert len(cf) == len(shifts)
    assert sorted(f['store'] for f in cf) == sorted(s.store for s in shifts)


def test_check_wires_is_a_facade_over_find_wire_shifts():
    comp = _shift_composite('float', 'overwrite[float]')
    from process_bigraph.wire_check import check_wires
    recorded = check_wires(comp, 'record')
    assert recorded == find_wire_shifts(comp)
    assert [s.store for s in recorded] == [('y',)]


def test_fallback_kernel_when_coupling_unavailable(monkeypatch, core):
    """The release gap: with the coupling kernel unavailable (``coupling_of``/
    ``couples`` are ``None`` when the import fails against an older
    bigraph-schema), wire_check falls back to its local kernel and detection is
    unchanged. Exercised by setting the module globals to ``None`` (auto-restored
    by monkeypatch, no reload, so no module-state pollution)."""
    monkeypatch.setattr(wc, 'coupling_of', None)
    monkeypatch.setattr(wc, 'couples', None)
    assert wc.update_rule(core.access('float')) == 'add'
    assert wc.update_rule(core.access('overwrite[float]')) == 'replace'
    assert wc.update_rule(core.access('tuple[float,float]')) is None
    # a shift is still detected via the fallback kernel...
    assert list(wc.iter_shifts(core.access('boolean'), core.access('const[boolean]'))) \
        == [((), 'replace', 'keep')]
    # ...and an own-rule producer is still honoured (isinstance fallback).
    assert list(wc.iter_shifts(core.access('overwrite[float]'), core.access('const[float]'))) == []

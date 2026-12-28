"""The coupling guarantee surface: the positive complement of the shift
obligations. ``find_resolved_couplings`` reports, per shared store that has at
least one producer and no coupling shift, that the store's coupling is resolved
and safe — the fact a trust/MCP consumer reads, alongside the negative shifts
that ``find_wire_shifts`` already finds.
"""
import pytest
from process_bigraph import allocate_core, Composite, process

pytest.importorskip("bigraph_schema.coupling")

from process_bigraph.wire_check import find_resolved_couplings, find_wire_shifts


def _build(out_type, watch_type, has_producer=True):
    """Prod emits ``out_type`` onto store y; Watch reads y as ``watch_type``.
    With ``has_producer=False`` nothing writes y (a read-only store)."""
    @process(inputs={}, outputs={'y': out_type})
    def _Prod(state, interval):
        return {'y': 1.0}

    @process(inputs={'y': watch_type}, outputs={})
    def _Watch(state, interval):
        return {}

    core = allocate_core()
    core.register_link('Prod', _Prod)
    core.register_link('Watch', _Watch)
    state = {
        'y': 0.0,
        'watch': {'_type': 'process', 'address': 'local:Watch', 'config': {},
                  'inputs': {'y': ['y']}, 'outputs': {}},
    }
    if has_producer:
        state['prod'] = {'_type': 'process', 'address': 'local:Prod', 'config': {},
                         'inputs': {}, 'outputs': {'y': ['y']}}
    return Composite({'state': state}, core=core)


def _by_store(resolved):
    return {r.store: r for r in resolved}


def _ftype(units):
    s = {'_type': 'float'}
    if units:
        s['_units'] = units
    return s


def _units_build(out_units, store_units):
    """Emit writes store x; Watch reads it. Store x declares ``store_units``."""
    @process(inputs={}, outputs={'out': _ftype(out_units)})
    def _Emit(state, interval):
        return {'out': 1.0}

    @process(inputs={'level': _ftype(store_units)}, outputs={})
    def _Watch(state, interval):
        return {}

    core = allocate_core()
    core.register_link('Emit', _Emit)
    core.register_link('Watch', _Watch)
    return Composite({'state': {
        'x': _ftype(store_units),
        'emit': {'_type': 'process', 'address': 'local:Emit', 'config': {},
                 'inputs': {}, 'outputs': {'out': ['x']}},
        'watch': {'_type': 'process', 'address': 'local:Watch', 'config': {},
                  'inputs': {'level': ['x']}, 'outputs': {}},
    }}, core=core)


def test_resolved_store_is_reported():
    # float output into a plain float store: add == add, no shift -> a guarantee
    resolved = find_resolved_couplings(_build('float', 'float'))
    by = _by_store(resolved)
    assert ('y',) in by
    r = by[('y',)]
    assert r.update_mode == 'add'
    assert r.dimension is None
    assert r.producers == 1
    assert r.trust == 'structural'


def test_shifting_store_is_not_a_guarantee():
    # float output into an overwrite store: a shift -> an obligation, never a guarantee
    composite = _build('float', 'overwrite[float]')
    assert {s.store for s in find_wire_shifts(composite)} == {('y',)}
    assert ('y',) not in _by_store(find_resolved_couplings(composite))


def test_read_only_store_is_absent():
    # store y is read by Watch but written by nobody -> not a coupling guarantee
    assert ('y',) not in _by_store(
        find_resolved_couplings(_build('float', 'float', has_producer=False)))


def test_own_rule_store_is_resolved():
    # an overwrite output into an overwrite store states its own rule -> no shift
    r = _by_store(find_resolved_couplings(_build('overwrite[float]', 'overwrite[float]')))
    assert ('y',) in r
    assert r[('y',)].update_mode == 'replace'


def test_dimension_is_recorded():
    # matching units on both sides: no shift, and the store's units are recorded
    r = _by_store(find_resolved_couplings(_units_build('mg', 'mg')))
    assert ('x',) in r
    assert r[('x',)].dimension == 'mg'


def test_guarantee_and_shift_are_mutually_exclusive():
    # across a composite that has both a resolved store and a shifting one, no
    # store is reported by both surfaces.
    composite = _build('float', 'overwrite[float]')  # y shifts
    shifted = {s.store for s in find_wire_shifts(composite)}
    guaranteed = {r.store for r in find_resolved_couplings(composite)}
    assert shifted.isdisjoint(guaranteed)


# --- the guarantee reaches the derived CompositeContract ------------------

def test_composite_contract_carries_resolved_coupling():
    from process_bigraph.contract_wiring import derive_composite_contract
    contract = derive_composite_contract(_build('float', 'float'))
    by = _by_store(contract.coupling)
    assert ('y',) in by
    assert by[('y',)].update_mode == 'add'
    assert by[('y',)].trust == 'structural'


def test_composite_contract_coupling_is_empty_when_a_store_shifts():
    from process_bigraph.contract_wiring import derive_composite_contract
    contract = derive_composite_contract(_build('float', 'overwrite[float]'))
    # the shifting store is an obligation, not a coupling guarantee
    assert ('y',) not in _by_store(contract.coupling)


def _mixed_granularity_build():
    """P1 writes the whole container store y (additive leaf a); P2 writes the
    leaf y.a directly as overwrite. The leaf y.a resolves to overwrite, so P1's
    additive update is silently overwritten — a #319 shift at ('y','a'). P2
    states its own rule at that leaf, so P2 alone yields no shift."""
    @process(inputs={}, outputs={'y': {'a': 'float'}})
    def _P1(state, interval):
        return {'y': {'a': 1.0}}

    @process(inputs={}, outputs={'a': 'overwrite[float]'})
    def _P2(state, interval):
        return {'a': 1.0}

    core = allocate_core()
    core.register_link('P1', _P1)
    core.register_link('P2', _P2)
    return Composite({'state': {
        'y': {'a': 0.0},
        'p1': {'_type': 'process', 'address': 'local:P1', 'config': {},
               'inputs': {}, 'outputs': {'y': ['y']}},
        'p2': {'_type': 'process', 'address': 'local:P2', 'config': {},
               'inputs': {}, 'outputs': {'a': ['y', 'a']}},
    }}, core=core)


def test_mixed_granularity_shift_is_not_also_guaranteed():
    # regression: a store that find_wire_shifts flags at a nested leaf must never
    # be reported as resolved, even when a second producer wires that leaf
    # directly without itself shifting. The two surfaces stay disjoint.
    composite = _mixed_granularity_build()
    shifted = {s.store for s in find_wire_shifts(composite)}
    guaranteed = {r.store for r in find_resolved_couplings(composite)}
    assert ('y', 'a') in shifted              # the hazard is detected
    assert shifted.isdisjoint(guaranteed)     # and never also guaranteed


def test_resolved_coupling_is_plain_serializable_data():
    # the MCP/trust surfaces read the guarantee as data -> it survives asdict
    import dataclasses
    from process_bigraph.contract_wiring import derive_composite_contract
    contract = derive_composite_contract(_build('float', 'float'))
    dumped = dataclasses.asdict(contract)
    entry = next(c for c in dumped['coupling'] if c['store'] == ('y',))
    assert entry['update_mode'] == 'add'
    assert entry['trust'] == 'structural'

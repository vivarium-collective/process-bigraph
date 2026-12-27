"""Phase 2: wire_check flags a shift when a producer and its store declare
DIFFERENT explicit boolean-combine modes (or/and/xor) — the store combines the
update differently than the producer declared. A plain producer (replace/add)
into a combine store is NOT flagged (legitimate aggregation).

Gated on a bigraph-schema whose ``couples`` carries the Phase-2 combine rule
(the kernel is the source of truth); skipped against an older release.
"""
import pytest

pytest.importorskip("bigraph_schema.coupling")
from bigraph_schema.coupling import Coupling, couples  # noqa: E402
from process_bigraph import allocate_core, Composite, Process  # noqa: E402
from process_bigraph.wire_check import find_wire_shifts  # noqa: E402

if couples(Coupling('or', None), Coupling('and', None)).ok:
    pytest.skip("installed bigraph-schema couples predates the Phase-2 combine rule",
                allow_module_level=True)


class Emit(Process):
    config_schema = {'type': 'string', 'value': 'quote'}

    def inputs(self):
        return {}

    def outputs(self):
        return {'out': self.config['type']}

    def update(self, state, interval):
        return {'out': self.config['value']}


class Watch(Process):
    config_schema = {'type': 'string'}

    def inputs(self):
        return {'level': self.config['type']}

    def outputs(self):
        return {}

    def update(self, state, interval):
        return {}


def _composite(out_type, watch_type, init=False):
    core = allocate_core()
    core.register_link('Emit', Emit)
    core.register_link('Watch', Watch)
    doc = {'state': {
        'x': init,
        'emit': {'_type': 'process', 'address': 'local:Emit',
                 'config': {'type': out_type, 'value': init}, 'interval': 1.0,
                 'inputs': {}, 'outputs': {'out': ['x']}},
        'watch': {'_type': 'process', 'address': 'local:Watch',
                  'config': {'type': watch_type}, 'interval': 1.0,
                  'inputs': {'level': ['x']}, 'outputs': {}},
    }, 'check_wires': 'off'}
    return Composite(doc, core=core)


def test_differing_combine_modes_are_flagged():
    shifts = find_wire_shifts(_composite('or[boolean]', 'and[boolean]'))
    assert [(s.port, s.store, s.declared, s.applied) for s in shifts] \
        == [('out', ('x',), 'or', 'and')]


def test_same_combine_mode_is_not_flagged():
    assert find_wire_shifts(_composite('or[boolean]', 'or[boolean]')) == []


def test_plain_boolean_into_a_combine_store_is_not_flagged():
    # boolean (mode 'replace') into an or store is legitimate aggregation,
    # NOT a Phase-2 shift — the producer declared no combination.
    assert find_wire_shifts(_composite('boolean', 'or[boolean]')) == []


def test_combine_shift_surfaces_in_the_audit():
    # the Phase-2 shift reaches audit_composite's WiringReport (the same surface
    # as every other coupling obligation).
    pytest.importorskip("bigraph_schema.contract_discharge")
    from process_bigraph.contract_wiring import audit_composite
    report = audit_composite(_composite('or[boolean]', 'and[boolean]'))
    coupling = [f for f in report.findings if f.get('axis') == 'coupling']
    assert len(coupling) == 1 and coupling[0]['store'] == ('x',)
    assert report.ok is False

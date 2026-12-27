"""Phase 3: wire_check flags units (dimension) shifts on a scalar leaf —
one-sided declared units and both-declared-but-incompatible units — the cases
core passes silently as scale 1.0. Compatible units (core converts) and
same/neither are never flagged.

Gated on a bigraph-schema whose ``couples`` judges the dimension axis.
"""
import pytest

pytest.importorskip("bigraph_schema.coupling")
from bigraph_schema.coupling import Coupling, couples  # noqa: E402
from process_bigraph import allocate_core, Composite, Process  # noqa: E402
from process_bigraph.wire_check import find_wire_shifts  # noqa: E402

if couples(Coupling('add', 'mg'), Coupling('add', None)).ok:
    pytest.skip("installed bigraph-schema couples predates the Phase-3 dimension axis",
                allow_module_level=True)


class Emit(Process):
    config_schema = {'out_type': 'tree'}

    def inputs(self):
        return {}

    def outputs(self):
        return {'out': self.config['out_type']}

    def update(self, state, interval):
        return {'out': 1.0}


class Watch(Process):
    config_schema = {'in_type': 'tree'}

    def inputs(self):
        return {'level': self.config['in_type']}

    def outputs(self):
        return {}

    def update(self, state, interval):
        return {}


def _ftype(units):
    s = {'_type': 'float'}
    if units:
        s['_units'] = units
    return s


def _composite(out_units, store_units):
    core = allocate_core()
    core.register_link('Emit', Emit)
    core.register_link('Watch', Watch)
    doc = {'state': {
        'x': _ftype(store_units),
        'emit': {'_type': 'process', 'address': 'local:Emit',
                 'config': {'out_type': _ftype(out_units)}, 'interval': 1.0,
                 'inputs': {}, 'outputs': {'out': ['x']}},
        'watch': {'_type': 'process', 'address': 'local:Watch',
                  'config': {'in_type': _ftype(store_units)}, 'interval': 1.0,
                  'inputs': {'level': ['x']}, 'outputs': {}},
    }, 'check_wires': 'off'}
    return Composite(doc, core=core)


def _unit_shifts(out_units, store_units):
    return [(s.port, s.store, s.declared, s.applied)
            for s in find_wire_shifts(_composite(out_units, store_units))]


def test_one_sided_units_are_flagged():
    # producer declares units, store does not -> silent passthrough
    assert _unit_shifts('mg', None) == [('out', ('x',), 'mg', None)]


def test_incompatible_units_are_blocked_at_build():
    # incompatible units are a hard build error (3b), so a real composite can't
    # be constructed to reach the audit — 3b supersedes the audit for this case.
    # (The static couples kernel still judges incompatibility; see the bs tests
    # and the end-to-end raise test below.)
    from pint import DimensionalityError
    with pytest.raises(DimensionalityError):
        _composite('fg', 'mol')


def test_compatible_units_are_not_flagged():
    # core converts mg<->g on the wire — not a hazard
    assert _unit_shifts('mg', 'g') == []


def test_same_units_are_not_flagged():
    assert _unit_shifts('mg', 'mg') == []


def test_no_units_are_not_flagged():
    assert _unit_shifts(None, None) == []


def test_incompatible_units_raise_end_to_end():
    # 3b (always-on): a real composite wiring dimensionally-incompatible units
    # must not run silently — the DimensionalityError surfaces through the
    # precompile wrappers at build/run, not get swallowed to scale 1.0.
    from pint import DimensionalityError
    with pytest.raises(DimensionalityError):
        comp = _composite('fg', 'mol')
        comp.run(1.0)


def test_compatible_units_still_run_end_to_end():
    # the 3b narrowing must not break a legitimate convertible-units composite
    comp = _composite('mg', 'g')
    comp.run(1.0)  # no raise


def test_units_shift_surfaces_in_the_audit():
    # the one-sided units shift (which 3b leaves buildable) reaches the audit's
    # WiringReport, like every other coupling obligation.
    pytest.importorskip("bigraph_schema.contract_discharge")
    from process_bigraph.contract_wiring import audit_composite
    report = audit_composite(_composite('mg', None))
    coupling = [f for f in report.findings if f.get('axis') == 'coupling']
    assert len(coupling) == 1 and coupling[0]['store'] == ('x',)
    assert report.ok is False

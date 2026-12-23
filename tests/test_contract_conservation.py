"""Conservation (multi-store) conditions through the wiring audit.

A conservation law such as ``outputs.a + outputs.b == 0`` relates several of an
edge's ports. The single-store restriction dropped it before — it reached neither
the derived contract nor the discharge engine, so conservation was runtime-only.
Here it is admitted to the audit, keyed by the SET of stores its ports wire to:

- a conservation ENSURES surfaces on the derived composite contract's outer ports
  (works against any bigraph-schema whose ``meet`` keeps an opaque relation); and
- a conservation REQUIRES discharges against a matching ENSURES on the same stores
  (needs the LinearAtom route — skipped until the installed bigraph-schema has it).

Extraction stays SOUND: a condition is admitted only when every port it names wires
to a distinct store and it names nothing else (no config/state, no second root).
"""
import pytest
from process_bigraph import allocate_core, Composite, process
from bigraph_schema.contract import ProcessContract, narrow_condition

from process_bigraph.contract_wiring import audit_composite, derive_composite_contract

pytest.importorskip("bigraph_schema.contract_discharge")

_HAS_LINEAR = True
try:
    from bigraph_schema.contract_discharge import as_linear_atom  # noqa: F401
except ImportError:
    _HAS_LINEAR = False

_needs_linear = pytest.mark.skipif(
    not _HAS_LINEAR,
    reason="installed bigraph-schema has no LinearAtom (conservation discharge route)",
)


def _contract(face, conds):
    c = ProcessContract(face=face)
    for kind, expr in conds:
        c = narrow_condition(c, kind, expr)
    return c


def _pump(ensures='outputs.a + outputs.b == 0'):
    @process(inputs={"src": "float"}, outputs={"a": "float", "b": "float"})
    def _Pump(state, interval):
        return {"a": -1.0, "b": 1.0}
    _Pump.contract = _contract(
        {'inputs': {'src': 'float'}, 'outputs': {'a': 'float', 'b': 'float'}},
        [('post', ensures)])
    return _Pump


# --- surfacing a conservation ensures (release-compatible) -------------------

def test_conservation_ensures_surfaces_on_outer_ports():
    core = allocate_core()
    core.register_link("Pump", _pump())
    doc = {
        "bridge": {"inputs": {}, "outputs": {"a_out": ["a"], "b_out": ["b"]}},
        "state": {"src": 0.0, "a": 0.0, "b": 0.0,
                  "pump": {"_type": "process", "address": "local:Pump", "config": {},
                           "inputs": {"src": ["src"]},
                           "outputs": {"a": ["a"], "b": ["b"]}}},
    }
    cc = derive_composite_contract(Composite(doc, core=core))
    assert 'outputs.a_out + outputs.b_out == 0' in cc.ensures


def test_single_store_ensures_still_surfaces_alongside_conservation():
    # A conservation ensures must not displace the ordinary single-store ensures.
    pump = _pump()
    pump.contract = _contract(
        {'inputs': {'src': 'float'}, 'outputs': {'a': 'float', 'b': 'float'}},
        [('post', 'outputs.a + outputs.b == 0'), ('post', 'outputs.a >= -1')])
    core = allocate_core()
    core.register_link("Pump", pump)
    doc = {
        "bridge": {"inputs": {}, "outputs": {"a_out": ["a"], "b_out": ["b"]}},
        "state": {"src": 0.0, "a": 0.0, "b": 0.0,
                  "pump": {"_type": "process", "address": "local:Pump", "config": {},
                           "inputs": {"src": ["src"]},
                           "outputs": {"a": ["a"], "b": ["b"]}}},
    }
    cc = derive_composite_contract(Composite(doc, core=core))
    assert 'outputs.a_out + outputs.b_out == 0' in cc.ensures
    assert 'outputs.a_out >= -1.0' in cc.ensures


# --- soundness of extraction: what must still be DROPPED ---------------------

def test_a_cross_root_condition_is_still_dropped():
    # outputs.a - inputs.src relates an input store and an output store; it is not a
    # pure single-root conservation ensures, so it must NOT surface as an ensures.
    pump = _pump(ensures='outputs.a - inputs.src == 0')
    core = allocate_core()
    core.register_link("Pump", pump)
    doc = {
        "bridge": {"inputs": {}, "outputs": {"a_out": ["a"], "b_out": ["b"]}},
        "state": {"src": 0.0, "a": 0.0, "b": 0.0,
                  "pump": {"_type": "process", "address": "local:Pump", "config": {},
                           "inputs": {"src": ["src"]},
                           "outputs": {"a": ["a"], "b": ["b"]}}},
    }
    cc = derive_composite_contract(Composite(doc, core=core))
    assert not any('inputs.src' in e for e in cc.ensures)


# --- discharging a conservation requires (needs the LinearAtom route) --------

def _pump_and_sink(sink_requires):
    pump = _pump()

    @process(inputs={"a": "float", "b": "float"}, outputs={"z": "float"})
    def _Sink(state, interval):
        return {"z": 1.0}
    _Sink.contract = _contract(
        {'inputs': {'a': 'float', 'b': 'float'}, 'outputs': {'z': 'float'}},
        [('pre', sink_requires)])

    core = allocate_core()
    core.register_link("Pump", pump)
    core.register_link("Sink", _Sink)
    doc = {"state": {
        "src": 0.0, "a": 0.0, "b": 0.0, "z": 0.0,
        "pump": {"_type": "process", "address": "local:Pump", "config": {},
                 "inputs": {"src": ["src"]}, "outputs": {"a": ["a"], "b": ["b"]}},
        "sink": {"_type": "process", "address": "local:Sink", "config": {},
                 "inputs": {"a": ["a"], "b": ["b"]}, "outputs": {"z": ["z"]}},
    }}
    return Composite(doc, core=core)


@_needs_linear
def test_matching_conservation_requires_is_discharged():
    report = audit_composite(_pump_and_sink('inputs.a + inputs.b == 0'))
    assert report.ok
    assert any(f['outcome'] == 'discharged' and 'store.a' in f['expr']
               for f in report.findings)


def test_mismatched_conservation_requires_is_a_composition_error():
    # Different coefficient ratio — the pump's a+b==0 does not entail a+2b==0. This
    # must be flagged whether or not the LinearAtom route is present (without it the
    # requires simply never discharges; with it, it is soundly refused).
    report = audit_composite(_pump_and_sink('inputs.a + 2*inputs.b == 0'))
    assert report.ok is False
    assert any(f['outcome'] == 'composition_error' and 'store.b' in f['expr']
               for f in report.findings)

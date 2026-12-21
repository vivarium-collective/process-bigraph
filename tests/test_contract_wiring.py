"""Layer 1c: audit a REAL Composite's wiring with the bigraph-schema discharge
engine — extract each child's resolved contract conditions + its port→store wiring,
restrict to the shared store, and classify discharged / composition_error /
composite_precondition / unfed_input. Self-contained (own allocate_core)."""
import pytest
from process_bigraph import allocate_core, Composite, process
from bigraph_schema.contract import ProcessContract, narrow_condition

from process_bigraph.contract_wiring import audit_composite

# The wire-discharge engine ships in bigraph-schema; skip until the installed
# release provides it (process-bigraph pins bigraph-schema from PyPI).
pytest.importorskip("bigraph_schema.contract_discharge")


def _contract(face, conds):
    c = ProcessContract(face=face)
    for item in conds:
        kind, expr = item[0], item[1]
        tol = item[2] if len(item) > 2 else 0.0
        c = narrow_condition(c, kind, expr, tol=tol)
    return c


def _build_tol(prod_tol, cons_tol):
    """Prod ensures y >= -tol (prod_tol); Cons requires y >= -tol (cons_tol), both on
    store 'y'. The per-condition tol is what decides entailment — y >= -prod_tol must
    entail y >= -cons_tol, i.e. prod_tol <= cons_tol."""
    @process(inputs={"x": "float"}, outputs={"y": "float"})
    def _Prod(state, interval):
        return {"y": 1.0}
    _Prod.contract = _contract(
        {'inputs': {'x': 'float'}, 'outputs': {'y': 'float'}},
        [('post', 'outputs.y >= -tol', prod_tol)])

    @process(inputs={"y": "float"}, outputs={"z": "float"})
    def _Cons(state, interval):
        return {"z": 1.0}
    _Cons.contract = _contract(
        {'inputs': {'y': 'float'}, 'outputs': {'z': 'float'}},
        [('pre', 'inputs.y >= -tol', cons_tol)])

    core = allocate_core()
    core.register_link("Prod", _Prod)
    core.register_link("Cons", _Cons)
    doc = {"state": {
        "x": 0.0, "y": 0.0, "z": 0.0,
        "prod": {"_type": "process", "address": "local:Prod", "config": {},
                 "inputs": {"x": ["x"]}, "outputs": {"y": ["y"]}},
        "cons": {"_type": "process", "address": "local:Cons", "config": {},
                 "inputs": {"y": ["y"]}, "outputs": {"z": ["z"]}},
    }}
    return Composite(doc, core=core)


def test_tol_mismatch_is_not_falsely_discharged():
    # Prod guarantees y >= -1.0 (tol=1.0); Cons needs y >= 0 (tol=0.0). NOT entailed.
    report = audit_composite(_build_tol(prod_tol=1.0, cons_tol=0.0))
    assert report.ok is False
    bad = [f for f in report.findings if f['store'] == ('y',) and f['severity'] == 'error']
    assert bad and bad[0]['outcome'] == 'composition_error'


def test_tol_substitution_allows_correct_discharge():
    # Prod guarantees y >= 0 (tol=0.0); Cons needs y >= -1.0 (tol=1.0). Entailed.
    report = audit_composite(_build_tol(prod_tol=0.0, cons_tol=1.0))
    assert report.ok
    assert any(f['store'] == ('y',) and f['outcome'] == 'discharged' for f in report.findings)


def _build(prod_ensures, cons_requires, *, bridge=None):
    @process(inputs={"x": "float"}, outputs={"y": "float"})
    def _Prod(state, interval):
        return {"y": 1.0}
    _Prod.contract = _contract(
        {'inputs': {'x': 'float'}, 'outputs': {'y': 'float'}},
        [('post', prod_ensures)])

    @process(inputs={"y": "float"}, outputs={"z": "float"})
    def _Cons(state, interval):
        return {"z": 1.0}
    _Cons.contract = _contract(
        {'inputs': {'y': 'float'}, 'outputs': {'z': 'float'}},
        [('pre', cons_requires)])

    core = allocate_core()
    core.register_link("Prod", _Prod)
    core.register_link("Cons", _Cons)
    doc = {"state": {
        "x": 0.0, "y": 0.0, "z": 0.0,
        "prod": {"_type": "process", "address": "local:Prod", "config": {},
                 "inputs": {"x": ["x"]}, "outputs": {"y": ["y"]}},
        "cons": {"_type": "process", "address": "local:Cons", "config": {},
                 "inputs": {"y": ["y"]}, "outputs": {"z": ["z"]}},
    }}
    if bridge:
        doc["bridge"] = bridge
    return Composite(doc, core=core)


def test_discharged_wire_on_a_real_composite():
    # Prod ensures y >= 0 on store 'y'; Cons requires y >= 0 on the same store.
    c = _build('outputs.y >= 0', 'inputs.y >= 0')
    report = audit_composite(c)
    assert report.ok
    outcomes = {f['outcome'] for f in report.findings if f['store'] == ('y',)}
    assert 'discharged' in outcomes
    assert not [f for f in report.findings if f['severity'] == 'error']


def test_composition_error_on_a_real_composite():
    # Prod only guarantees y <= 10; Cons needs y <= 5 → not entailed, store is internal.
    c = _build('outputs.y <= 10', 'inputs.y <= 5')
    report = audit_composite(c)
    assert report.ok is False
    bad = [f for f in report.findings if f['store'] == ('y',) and f['severity'] == 'error']
    assert bad and bad[0]['outcome'] == 'composition_error'


def test_composite_precondition_from_a_bridge_input():
    # A consumer requires q >= 0 on a store supplied by the composite's bridge input
    # (no internal producer) → the obligation is pulled up as the composite's requires.
    @process(inputs={"q": "float"}, outputs={"z": "float"})
    def _Cons(state, interval):
        return {"z": 1.0}
    _Cons.contract = _contract(
        {'inputs': {'q': 'float'}, 'outputs': {'z': 'float'}},
        [('pre', 'inputs.q >= 0')])

    core = allocate_core()
    core.register_link("Cons", _Cons)
    doc = {
        "bridge": {"inputs": {"q_in": ["q"]}, "outputs": {}},
        "state": {
            "q": 0.0, "z": 0.0,
            "cons": {"_type": "process", "address": "local:Cons", "config": {},
                     "inputs": {"q": ["q"]}, "outputs": {"z": ["z"]}},
        },
    }
    report = audit_composite(Composite(doc, core=core))
    pre = [f for f in report.findings if f['store'] == ('q',)]
    assert pre and pre[0]['outcome'] == 'composite_precondition'
    assert any('store.q' in r for r in report.composite_requires)
    # a pulled-up precondition is not an error
    assert not [f for f in report.findings if f['store'] == ('q',) and f['severity'] == 'error']

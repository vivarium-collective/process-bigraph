"""C02a: static, document-level contract audit — audit a composite DOCUMENT before it
is constructed, resolving each edge's class and class-level contract, and running the
SAME discharge engine as the live audit. Verifies (1) static findings agree with the
runtime :func:`audit_composite` on admissible and on composition-error graphs; (2) the
honest listings — missing semantic contracts, unresolved addresses, unwired face ports —
each fail closed rather than being guessed or silently passed. Self-contained."""
import pytest
from process_bigraph import allocate_core, Composite, process
from bigraph_schema.contract import ProcessContract, narrow_condition

from process_bigraph.contract_wiring import audit_composite
from process_bigraph.contract_static import static_audit, resolve_edge_class

# The wire-discharge engine ships in bigraph-schema; skip until the installed release
# provides it (process-bigraph pins bigraph-schema from PyPI).
pytest.importorskip("bigraph_schema.contract_discharge")


def _contract(face, conds):
    c = ProcessContract(face=face)
    for kind, expr in conds:
        c = narrow_condition(c, kind, expr)
    return c


def _prod_cons_core():
    @process(inputs={"x": "float"}, outputs={"y": "float"})
    def _Prod(state, interval):
        return {"y": 1.0}

    @process(inputs={"y": "float"}, outputs={"z": "float"})
    def _Cons(state, interval):
        return {"z": 1.0}

    @process(inputs={"z": "float"}, outputs={"w": "float"})
    def _Plain(state, interval):          # deliberately no .contract annotation
        return {"w": 1.0}

    core = allocate_core()
    core.register_link("Prod", _Prod)
    core.register_link("Cons", _Cons)
    core.register_link("Plain", _Plain)
    return core, _Prod, _Cons


def _doc(prod_ensures, cons_requires):
    return {"state": {
        "x": 0.0, "y": 0.0, "z": 0.0,
        "prod": {"_type": "process", "address": "local:Prod", "config": {},
                 "inputs": {"x": ["x"]}, "outputs": {"y": ["y"]}},
        "cons": {"_type": "process", "address": "local:Cons", "config": {},
                 "inputs": {"y": ["y"]}, "outputs": {"z": ["z"]}},
    }}


def _annotate(prod, cons, prod_ensures, cons_requires):
    prod.contract = _contract({'inputs': {'x': 'float'}, 'outputs': {'y': 'float'}},
                              [('post', prod_ensures)])
    cons.contract = _contract({'inputs': {'y': 'float'}, 'outputs': {'z': 'float'}},
                              [('pre', cons_requires)])


def _outcomes(findings):
    return {(f['store'], f['outcome']) for f in findings}


def test_static_agrees_with_runtime_on_an_admissible_graph():
    core, prod, cons = _prod_cons_core()
    _annotate(prod, cons, 'outputs.y >= 0', 'inputs.y >= 0')
    doc = _doc('outputs.y >= 0', 'inputs.y >= 0')

    static = static_audit(doc, core)
    runtime = audit_composite(Composite(doc, core=core))

    assert static.ok and runtime.ok
    # Same engine, same obligations -> identical (store, outcome) findings.
    assert _outcomes(static.wiring_report.findings) == _outcomes(runtime.findings)
    assert any(s == ('y',) and o == 'discharged' for s, o in _outcomes(static.wiring_report.findings))
    assert static.coverage == (2, 2)
    assert static.missing_contracts == ()


def test_static_flags_composition_error_like_runtime():
    core, prod, cons = _prod_cons_core()
    _annotate(prod, cons, 'outputs.y <= 10', 'inputs.y <= 5')   # 10 does not entail 5
    doc = _doc('outputs.y <= 10', 'inputs.y <= 5')

    static = static_audit(doc, core)
    runtime = audit_composite(Composite(doc, core=core))

    assert static.ok is False and runtime.ok is False
    assert _outcomes(static.wiring_report.findings) == _outcomes(runtime.findings)
    bad = [f for f in static.wiring_report.findings
           if f['store'] == ('y',) and f['severity'] == 'error']
    assert bad and bad[0]['outcome'] == 'composition_error'


def test_static_completes_default_wiring_like_runtime():
    # The consumer OMITS its wiring entirely; construction default-wires cons.inputs.y
    # to the same-named store 'y'. A static audit that read only explicit wiring would
    # never see the consumer's obligation and would falsely pass. With default
    # completion it must report the SAME composition_error the runtime does.
    core, prod, cons = _prod_cons_core()
    _annotate(prod, cons, 'outputs.y <= 10', 'inputs.y <= 5')   # 10 does not entail 5
    doc = {"state": {
        "x": 0.0, "y": 0.0, "z": 0.0,
        "prod": {"_type": "process", "address": "local:Prod", "config": {},
                 "inputs": {"x": ["x"]}, "outputs": {"y": ["y"]}},
        # cons declares no inputs/outputs: both default-complete to same-named stores.
        "cons": {"_type": "process", "address": "local:Cons", "config": {}},
    }}

    static = static_audit(doc, core)
    runtime = audit_composite(Composite(doc, core=core))

    assert static.ok is False and runtime.ok is False
    assert _outcomes(static.wiring_report.findings) == _outcomes(runtime.findings)
    assert any(s == ('y',) and o == 'composition_error'
               for s, o in _outcomes(static.wiring_report.findings))


def test_missing_semantic_contract_is_listed_not_guessed():
    core, prod, cons = _prod_cons_core()
    _annotate(prod, cons, 'outputs.y >= 0', 'inputs.y >= 0')
    doc = _doc('outputs.y >= 0', 'inputs.y >= 0')
    # Add a third edge whose class carries no semantic contract.
    doc["state"]["w"] = 0.0
    doc["state"]["plain"] = {"_type": "process", "address": "local:Plain", "config": {},
                             "inputs": {"z": ["z"]}, "outputs": {"w": ["w"]}}

    static = static_audit(doc, core)
    assert ("plain",) in static.missing_contracts
    assert static.coverage == (2, 3)                 # 2 of 3 edges annotated
    # A missing annotation is LISTED, not turned into an error or a guessed obligation.
    assert static.ok
    assert not any(f['store'] == ('w',) for f in static.wiring_report.findings)


def test_unresolved_address_fails_closed_before_construction():
    core, prod, cons = _prod_cons_core()
    _annotate(prod, cons, 'outputs.y >= 0', 'inputs.y >= 0')
    doc = _doc('outputs.y >= 0', 'inputs.y >= 0')
    doc["state"]["ghost"] = {"_type": "process", "address": "local:DoesNotExist",
                             "config": {}, "inputs": {}, "outputs": {}}

    static = static_audit(doc, core)
    # The incorrect model is explicitly rejected by the static audit — no Composite
    # construction (which would crash deep in realize) is needed.
    assert static.ok is False
    assert (("ghost",), "local:DoesNotExist") in static.unresolved_addresses


def test_unfed_required_obligation_is_reported():
    # A consumer requires q >= 0 on a store with no internal producer and no bridge
    # input supplying it -> an unknown/unfed required obligation, caught statically.
    @process(inputs={"q": "float"}, outputs={"z": "float"})
    def _Cons(state, interval):
        return {"z": 1.0}
    _Cons.contract = _contract({'inputs': {'q': 'float'}, 'outputs': {'z': 'float'}},
                               [('pre', 'inputs.q >= 0')])
    core = allocate_core()
    core.register_link("Cons", _Cons)
    doc = {"state": {
        "q": 0.0, "z": 0.0,
        "cons": {"_type": "process", "address": "local:Cons", "config": {},
                 "inputs": {"q": ["q"]}, "outputs": {"z": ["z"]}},
    }}

    static = static_audit(doc, core)
    assert static.ok is False
    assert any(f['store'] == ('q',) and f['outcome'] == 'unfed_input'
               for f in static.wiring_report.findings)


def test_face_port_not_wired_is_listed_as_a_gap():
    @process(inputs={"x": "float"}, outputs={"y": "float"})
    def _Prod(state, interval):
        return {"y": 1.0}
    # Face declares an input 'x' and output 'y', but the document wires only 'y'.
    _Prod.contract = _contract({'inputs': {'x': 'float'}, 'outputs': {'y': 'float'}},
                               [('post', 'outputs.y >= 0')])
    core = allocate_core()
    core.register_link("Prod", _Prod)
    doc = {"state": {
        "y": 0.0,
        "prod": {"_type": "process", "address": "local:Prod", "config": {},
                 "inputs": {}, "outputs": {"y": ["y"]}},   # 'x' declared but unwired
    }}

    static = static_audit(doc, core)
    assert (("prod",), "inputs", "x") in static.wiring_gaps


def test_resolve_edge_class_handles_link_and_miss():
    core, prod, cons = _prod_cons_core()
    assert resolve_edge_class("local:Prod", core) is prod
    assert resolve_edge_class("local:Nope", core) is None
    assert resolve_edge_class(None, core) is None

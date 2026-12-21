"""Layer 2: the DERIVED Composite contract — requires/ensures/frame/invariants/
obligations computed from a live Composite's wiring + its edges' contracts, not
authored. Requires are pushed back to the composite's outer input ports; ensures
are pushed forward (met across writers) to its outer output ports."""
import pytest
from process_bigraph import allocate_core, Composite, process
from bigraph_schema.contract import ProcessContract, narrow_condition

from process_bigraph.contract_wiring import derive_composite_contract, CompositeContract

pytest.importorskip("bigraph_schema.contract_discharge")


def _contract(face, conds):
    c = ProcessContract(face=face)
    for kind, expr in conds:
        c = narrow_condition(c, kind, expr)
    return c


def test_ensures_pushed_to_outer_output_port():
    @process(inputs={"x": "float"}, outputs={"y": "float"})
    def _Prod(state, interval):
        return {"y": 1.0}
    _Prod.contract = _contract(
        {'inputs': {'x': 'float'}, 'outputs': {'y': 'float'}},
        [('post', 'outputs.y >= 0')])

    core = allocate_core()
    core.register_link("Prod", _Prod)
    doc = {
        "bridge": {"inputs": {}, "outputs": {"y_out": ["y"]}},
        "state": {"x": 0.0, "y": 0.0,
                  "prod": {"_type": "process", "address": "local:Prod", "config": {},
                           "inputs": {"x": ["x"]}, "outputs": {"y": ["y"]}}},
    }
    cc = derive_composite_contract(Composite(doc, core=core))
    assert 'outputs.y_out >= 0.0' in cc.ensures


def test_requires_pushed_to_outer_input_port():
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
        "state": {"q": 0.0, "z": 0.0,
                  "cons": {"_type": "process", "address": "local:Cons", "config": {},
                           "inputs": {"q": ["q"]}, "outputs": {"z": ["z"]}}},
    }
    cc = derive_composite_contract(Composite(doc, core=core))
    assert 'inputs.q_in >= 0' in cc.requires
    # a store read but never written is a frame store (passed through unchanged)
    assert ('q',) in cc.frame


def test_ensures_meet_of_two_writers_is_the_weaker_guarantee():
    @process(inputs={"x": "float"}, outputs={"y": "float"})
    def _A(state, interval):
        return {"y": 1.0}
    _A.contract = _contract({'inputs': {'x': 'float'}, 'outputs': {'y': 'float'}},
                            [('post', 'outputs.y >= 5')])

    @process(inputs={"x": "float"}, outputs={"y": "float"})
    def _B(state, interval):
        return {"y": 1.0}
    _B.contract = _contract({'inputs': {'x': 'float'}, 'outputs': {'y': 'float'}},
                            [('post', 'outputs.y >= 0')])

    core = allocate_core()
    core.register_link("A", _A)
    core.register_link("B", _B)
    doc = {
        "bridge": {"inputs": {}, "outputs": {"y_out": ["y"]}},
        "state": {"x": 0.0, "y": 0.0,
                  "a": {"_type": "process", "address": "local:A", "config": {},
                        "inputs": {"x": ["x"]}, "outputs": {"y": ["y"]}},
                  "b": {"_type": "process", "address": "local:B", "config": {},
                        "inputs": {"x": ["x"]}, "outputs": {"y": ["y"]}}},
    }
    cc = derive_composite_contract(Composite(doc, core=core))
    # weakest common guarantee is y >= 0, not y >= 5
    assert 'outputs.y_out >= 0.0' in cc.ensures
    assert 'outputs.y_out >= 5.0' not in cc.ensures


def test_ensures_not_overclaimed_when_a_co_writer_has_no_ensures():
    # `a` writes store y guaranteeing y >= 0; `b` ALSO writes y with NO ensures
    # (it sets y = -999). The composite must NOT guarantee y_out >= 0.
    @process(inputs={"x": "float"}, outputs={"y": "float"})
    def _A(state, interval):
        return {"y": 1.0}
    _A.contract = _contract({'inputs': {'x': 'float'}, 'outputs': {'y': 'float'}},
                            [('post', 'outputs.y >= 0')])

    @process(inputs={"x": "float"}, outputs={"y": "float"})
    def _B(state, interval):
        return {"y": -999.0}
    _B.contract = _contract({'inputs': {'x': 'float'}, 'outputs': {'y': 'float'}}, [])

    core = allocate_core()
    core.register_link("A", _A)
    core.register_link("B", _B)
    doc = {
        "bridge": {"inputs": {}, "outputs": {"y_out": ["y"]}},
        "state": {"x": 0.0, "y": 0.0,
                  "a": {"_type": "process", "address": "local:A", "config": {},
                        "inputs": {"x": ["x"]}, "outputs": {"y": ["y"]}},
                  "b": {"_type": "process", "address": "local:B", "config": {},
                        "inputs": {"x": ["x"]}, "outputs": {"y": ["y"]}}},
    }
    cc = derive_composite_contract(Composite(doc, core=core))
    assert cc.ensures == ()


def test_invariant_not_promoted_when_a_co_writer_has_no_ensures():
    # `w` writes y (ensures y>=0, invariant y>=0); `b` also writes y with no ensures.
    @process(inputs={"y": "float"}, outputs={"y": "float"})
    def _W(state, interval):
        return {"y": 1.0}
    _W.contract = _contract(
        {'inputs': {'y': 'float'}, 'outputs': {'y': 'float'}},
        [('post', 'outputs.y >= 0'), ('invariant', 'inputs.y >= 0')])

    @process(inputs={"x": "float"}, outputs={"y": "float"})
    def _B(state, interval):
        return {"y": -999.0}
    _B.contract = _contract({'inputs': {'x': 'float'}, 'outputs': {'y': 'float'}}, [])

    core = allocate_core()
    core.register_link("W", _W)
    core.register_link("B", _B)
    doc = {"state": {"x": 0.0, "y": 0.0,
                     "w": {"_type": "process", "address": "local:W", "config": {},
                           "inputs": {"y": ["y"]}, "outputs": {"y": ["y"]}},
                     "b": {"_type": "process", "address": "local:B", "config": {},
                           "inputs": {"x": ["x"]}, "outputs": {"y": ["y"]}}}}
    cc = derive_composite_contract(Composite(doc, core=core))
    assert 'store.y >= 0' not in cc.invariants
    assert [o for o in cc.obligations if o.get('outcome') == 'invariant_not_preserved']


def test_invariant_promoted_when_every_writer_preserves_it():
    @process(inputs={"y": "float"}, outputs={"y": "float"})
    def _W(state, interval):
        return {"y": 1.0}
    _W.contract = _contract(
        {'inputs': {'y': 'float'}, 'outputs': {'y': 'float'}},
        [('post', 'outputs.y >= 0'), ('invariant', 'inputs.y >= 0')])

    core = allocate_core()
    core.register_link("W", _W)
    doc = {"state": {"y": 0.0,
                     "w": {"_type": "process", "address": "local:W", "config": {},
                           "inputs": {"y": ["y"]}, "outputs": {"y": ["y"]}}}}
    cc = derive_composite_contract(Composite(doc, core=core))
    assert 'store.y >= 0' in cc.invariants
    assert not [o for o in cc.obligations if o.get('outcome') == 'invariant_not_preserved']


def test_invariant_not_promoted_becomes_an_obligation():
    @process(inputs={"y": "float"}, outputs={"y": "float"})
    def _W(state, interval):
        return {"y": 1.0}
    _W.contract = _contract(
        {'inputs': {'y': 'float'}, 'outputs': {'y': 'float'}},
        [('post', 'outputs.y >= 0'), ('invariant', 'inputs.y >= 5')])

    core = allocate_core()
    core.register_link("W", _W)
    doc = {"state": {"y": 0.0,
                     "w": {"_type": "process", "address": "local:W", "config": {},
                           "inputs": {"y": ["y"]}, "outputs": {"y": ["y"]}}}}
    cc = derive_composite_contract(Composite(doc, core=core))
    assert 'store.y >= 5' not in cc.invariants
    assert [o for o in cc.obligations if o.get('outcome') == 'invariant_not_preserved']


def test_describe_contract_method_returns_the_triple():
    @process(inputs={"x": "float"}, outputs={"y": "float"})
    def _Prod(state, interval):
        return {"y": 1.0}
    _Prod.contract = _contract({'inputs': {'x': 'float'}, 'outputs': {'y': 'float'}},
                               [('post', 'outputs.y >= 0')])

    core = allocate_core()
    core.register_link("Prod", _Prod)
    doc = {
        "bridge": {"inputs": {}, "outputs": {"y_out": ["y"]}},
        "state": {"x": 0.0, "y": 0.0,
                  "prod": {"_type": "process", "address": "local:Prod", "config": {},
                           "inputs": {"x": ["x"]}, "outputs": {"y": ["y"]}}},
    }
    cc = Composite(doc, core=core).describe_contract()
    assert isinstance(cc, CompositeContract)
    assert 'outputs.y_out >= 0.0' in cc.ensures

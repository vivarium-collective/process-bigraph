"""Layer 3: opt-in runtime enforcement of edge contracts on a live run, gated by
VIVARIUM_WORKBENCH_CONTRACTS (off | observe | enforce). requires are checked against
each edge's input view before it runs; ensures against the value it returns. A
condition that can't be evaluated on the data is skipped, never a false violation."""
import pytest
from process_bigraph import allocate_core, Composite, process
from bigraph_schema.contract import ProcessContract, narrow_condition

try:
    from bigraph_schema.contract_expr import evaluate  # noqa: F401  (needs Layer 3 engine)
except ImportError:
    pytest.skip("bigraph_schema.contract_expr.evaluate not available",
                allow_module_level=True)

from process_bigraph.contract_runtime import ContractViolation, contract_mode


def _contract(face, conds):
    c = ProcessContract(face=face)
    for kind, expr in conds:
        c = narrow_condition(c, kind, expr)
    return c


def _build_requires(x_value, requires='inputs.x >= 0'):
    @process(inputs={"x": "float"}, outputs={"x": "float"})
    def _P(state, interval):
        return {"x": 0.0}
    _P.contract = _contract({'inputs': {'x': 'float'}, 'outputs': {'x': 'float'}},
                            [('pre', requires)])
    core = allocate_core()
    core.register_link("P", _P)
    doc = {"state": {"x": x_value,
                     "p": {"_type": "process", "address": "local:P", "config": {},
                           "interval": 1.0, "inputs": {"x": ["x"]}, "outputs": {"x": ["x"]}}}}
    return Composite(doc, core=core)


def test_enforce_raises_on_requires_violation(monkeypatch):
    monkeypatch.setenv('VIVARIUM_WORKBENCH_CONTRACTS', 'enforce')
    sim = _build_requires(x_value=-1.0)
    with pytest.raises(ContractViolation) as excinfo:
        sim.run(1.0)
    assert excinfo.value.kind == 'requires'


def test_enforce_passes_when_requires_satisfied(monkeypatch):
    monkeypatch.setenv('VIVARIUM_WORKBENCH_CONTRACTS', 'enforce')
    sim = _build_requires(x_value=1.0)
    sim.run(1.0)  # no raise


def test_observe_collects_without_raising(monkeypatch):
    monkeypatch.setenv('VIVARIUM_WORKBENCH_CONTRACTS', 'observe')
    sim = _build_requires(x_value=-1.0)
    sim.run(1.0)
    assert any(v.kind == 'requires' for v in sim._contract_enforcer.violations)


def test_off_by_default_does_not_check(monkeypatch):
    monkeypatch.delenv('VIVARIUM_WORKBENCH_CONTRACTS', raising=False)
    assert contract_mode() == 'off'
    sim = _build_requires(x_value=-1.0)
    sim.run(1.0)  # no raise, no enforcement


def test_array_port_ensures_does_not_crash_and_checks_elementwise(monkeypatch):
    # Simulation ports commonly hold numpy arrays — enforcement must evaluate the
    # contract elementwise, not crash on bool(array).
    np = pytest.importorskip('numpy')
    monkeypatch.setenv('VIVARIUM_WORKBENCH_CONTRACTS', 'enforce')

    def _sim(values):
        @process(inputs={"m": "list[float]"}, outputs={"m": "list[float]"})
        def _P(state, interval):
            return {"m": np.array(values)}
        _P.contract = _contract({'inputs': {'m': 'list[float]'}, 'outputs': {'m': 'list[float]'}},
                                [('post', 'all(outputs.m >= 0)')])
        core = allocate_core()
        core.register_link("P", _P)
        doc = {"state": {"m": [0.0, 0.0],
                         "p": {"_type": "process", "address": "local:P", "config": {},
                               "interval": 1.0, "inputs": {"m": ["m"]}, "outputs": {"m": ["m"]}}}}
        return Composite(doc, core=core)

    _sim([1.0, 2.0]).run(1.0)  # all >= 0 → no crash, no violation
    with pytest.raises(ContractViolation) as excinfo:
        _sim([1.0, -2.0]).run(1.0)
    assert excinfo.value.kind == 'ensures'


def test_enforce_raises_on_ensures_violation(monkeypatch):
    monkeypatch.setenv('VIVARIUM_WORKBENCH_CONTRACTS', 'enforce')

    @process(inputs={"x": "float"}, outputs={"x": "float"})
    def _P(state, interval):
        return {"x": -5.0}
    _P.contract = _contract({'inputs': {'x': 'float'}, 'outputs': {'x': 'float'}},
                            [('post', 'outputs.x >= 0')])
    core = allocate_core()
    core.register_link("P", _P)
    doc = {"state": {"x": 1.0,
                     "p": {"_type": "process", "address": "local:P", "config": {},
                           "interval": 1.0, "inputs": {"x": ["x"]}, "outputs": {"x": ["x"]}}}}
    sim = Composite(doc, core=core)
    with pytest.raises(ContractViolation) as excinfo:
        sim.run(1.0)
    assert excinfo.value.kind == 'ensures'

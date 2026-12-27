"""Phase 1b, Task 3: authored-coupling reconciliation (design §2).

ProcessContract.coupling[direction][port] may supply a non-inferable dimension
or restate an inferred one, but inference is the floor: a key present in BOTH
the authored entry and the type-inferred coupling that DISAGREES is a
composition_error (authoring never silently contradicts the type). An absent
`coupling` field is a getattr-safe no-op. The conflict reaches both the
audit_composite report and derive_composite_contract's obligations.
"""
import pytest
from process_bigraph import allocate_core, Composite, process
from process_bigraph.contract_wiring import audit_composite, derive_composite_contract
from bigraph_schema.contract import ProcessContract

pytest.importorskip("bigraph_schema.contract_discharge")
pytest.importorskip("bigraph_schema.coupling")


def _authored_conflicts(findings):
    return [f for f in findings if f.get('reason') == 'authored_coupling_conflict']


def _build(coupling=None):
    @process(inputs={}, outputs={'y': 'float'})
    def _Prod(state, interval):
        return {'y': 1.0}
    if coupling is not None:
        _Prod.contract = ProcessContract(
            face={'inputs': {}, 'outputs': {'y': 'float'}}, coupling=coupling)

    core = allocate_core()
    core.register_link('Prod', _Prod)
    doc = {'state': {
        'y': 0.0,
        'prod': {'_type': 'process', 'address': 'local:Prod', 'config': {},
                 'inputs': {}, 'outputs': {'y': ['y']}},
    }}
    return Composite(doc, core=core)


def test_authored_coupling_disagreement_is_composition_error():
    # port type 'float' infers update_mode 'add'; author says 'replace' -> conflict
    report = audit_composite(_build({'outputs': {'y': {'update_mode': 'replace'}}}))
    conflicts = _authored_conflicts(report.findings)
    assert len(conflicts) == 1
    assert conflicts[0]['outcome'] == 'composition_error'
    assert conflicts[0]['port'] == 'y'
    assert (conflicts[0]['authored'], conflicts[0]['inferred']) == ('replace', 'add')
    assert report.ok is False


def test_authored_coupling_agreement_is_clean():
    # author restates the inferred 'add' -> no conflict
    report = audit_composite(_build({'outputs': {'y': {'update_mode': 'add'}}}))
    assert _authored_conflicts(report.findings) == []


def test_authored_dimension_is_carried_when_non_inferable():
    # 'float' infers dimension None; author supplies 'mg' -> supplements, not a conflict
    report = audit_composite(_build({'outputs': {'y': {'dimension': 'mg'}}}))
    assert _authored_conflicts(report.findings) == []


def test_missing_coupling_field_is_noop():
    # a process with no authored coupling -> no authored-conflict finding
    report = audit_composite(_build(coupling=None))
    assert _authored_conflicts(report.findings) == []


def test_conflict_reaches_derive_composite_contract_obligations():
    cc = derive_composite_contract(_build({'outputs': {'y': {'update_mode': 'replace'}}}))
    assert _authored_conflicts(cc.obligations)

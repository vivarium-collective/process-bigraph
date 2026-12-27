"""Phase 1b, Task 2: the coupling axis is folded into audit_composite — a wiring
that would change what an update means (the #319 hazard) surfaces as a coupling
obligation in the WiringReport, alongside the value-discharge findings.

Detection is the #319 detector (find_wire_shifts), now kernel-backed; this test
pins that its shifts reach the audit report. Units are NOT compared in Phase 1.
"""
import pytest
from process_bigraph import allocate_core, Composite, process
from process_bigraph.contract_wiring import audit_composite
from process_bigraph.wire_check import find_wire_shifts

# audit_composite needs the bigraph-schema wire-discharge engine; the coupling
# fold uses find_wire_shifts, which has its own kernel fallback, so only
# contract_discharge gates this file.
pytest.importorskip("bigraph_schema.contract_discharge")


def _coupling_findings(report):
    return [f for f in report.findings if f.get('axis') == 'coupling']


def _build(out_type, watch_type):
    """Prod emits `out_type` onto store y; Watch reads y as `watch_type`,
    contributing to the store's resolved type. A coupling shift arises when the
    resolved store mode does not preserve the producer's own mode."""
    @process(inputs={}, outputs={'y': out_type})
    def _Prod(state, interval):
        return {'y': 1.0}

    @process(inputs={'y': watch_type}, outputs={})
    def _Watch(state, interval):
        return {}

    core = allocate_core()
    core.register_link('Prod', _Prod)
    core.register_link('Watch', _Watch)
    doc = {'state': {
        'y': 0.0,
        'prod': {'_type': 'process', 'address': 'local:Prod', 'config': {},
                 'inputs': {}, 'outputs': {'y': ['y']}},
        'watch': {'_type': 'process', 'address': 'local:Watch', 'config': {},
                  'inputs': {'y': ['y']}, 'outputs': {}},
    }}
    return Composite(doc, core=core)


def test_audit_composite_reports_coupling_shift():
    # additive output into a store an overwrite reader forces to replace
    report = audit_composite(_build('float', 'overwrite[float]'))
    cf = _coupling_findings(report)
    assert len(cf) == 1
    assert cf[0]['store'] == ('y',)
    assert cf[0]['outcome'] == 'composition_error'
    assert cf[0]['severity'] == 'error'
    assert report.ok is False


def test_audit_composite_no_shift_when_modes_agree():
    # float output into a plain float store: add == add, no coupling obligation
    assert _coupling_findings(audit_composite(_build('float', 'float'))) == []


def test_audit_composite_overwrite_output_is_not_a_shift():
    # an overwrite output states its own rule -> never a shift (the #319 asymmetry)
    assert _coupling_findings(audit_composite(_build('overwrite[float]', 'overwrite[float]'))) == []


def test_audit_flags_one_sided_units_in_phase3():
    # Phase 3: the output declares units but the store resolves unitless (the
    # 0.0 init dominates resolution), so the value passes through unconverted —
    # a one-sided units shift the dimension axis now flags. (Phase 1 did not
    # compare units at all; this pins the Phase-3 behaviour.)
    findings = _coupling_findings(audit_composite(_build('float[mg]', 'float[g]')))
    assert len(findings) == 1 and findings[0]['store'] == ('y',)


def test_coupling_findings_match_find_wire_shifts():
    comp = _build('float', 'overwrite[float]')
    shifts = find_wire_shifts(comp)
    cf = _coupling_findings(audit_composite(comp))
    assert len(cf) == len(shifts) == 1
    assert cf[0]['store'] == shifts[0].store

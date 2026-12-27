"""Phase 1b, Task 1: wire_check's leaf classification is driven by the
bigraph_schema.coupling kernel (coupling_of / couples), not by isinstance
against bigraph-schema-internal classes.

Behaviour is unchanged (test_wire_check.py guards that, bit-identical). What
these tests pin is the *seam*: wire_check's leaf decisions flow THROUGH
coupling_of, so a rename of a bigraph-schema-internal schema class — which
coupling_of absorbs — cannot silently degrade detection to a false negative
(the concern #319's review raised). Proven by substituting coupling_of and
watching wire_check follow it."""
import pytest

pytest.importorskip("bigraph_schema.coupling")

from bigraph_schema.coupling import Coupling, coupling_of  # noqa: E402
import process_bigraph.wire_check as wc  # noqa: E402
from process_bigraph import allocate_core  # noqa: E402

PROBES = ['float', 'integer', 'overwrite[float]', 'const[float]', 'quote',
          'boolean', 'string', 'path', 'map[float]', 'list[float]',
          'set[float]', 'tuple[float,float]']


@pytest.fixture
def core():
    return allocate_core()


def test_update_rule_delegates_to_coupling_of(monkeypatch, core):
    """update_rule(schema) reads coupling_of(schema).update_mode — proven by
    making coupling_of report an unusual mode and seeing update_rule follow."""
    monkeypatch.setattr(wc, 'coupling_of', lambda s: Coupling(
        update_mode='append', dimension=None, states_own_rule=False))
    assert wc.update_rule(core.access('float')) == 'append'  # not 'add', float's real mode


def test_own_rule_skip_reads_states_own_rule(monkeypatch, core):
    """iter_shifts skips the producer by states_own_rule (a CLASS fact from the
    kernel), not by its own update_mode. Make coupling_of claim a boolean
    producer states its own rule and the boolean->const store stops shifting."""
    def own_rule(schema):
        c = coupling_of(schema)
        return Coupling(update_mode=c.update_mode, dimension=c.dimension,
                        states_own_rule=True)
    monkeypatch.setattr(wc, 'coupling_of', own_rule)
    assert list(wc.iter_shifts(core.access('boolean'), core.access('const[boolean]'))) == []


def test_update_rule_parity_with_coupling_of(core):
    """Characterisation guard (green today, must stay green): update_rule is
    exactly coupling_of(schema).update_mode across the closed type set."""
    for t in PROBES:
        schema = core.access(t)
        assert wc.update_rule(schema) == coupling_of(schema).update_mode, t


def test_own_rule_skip_is_by_class_not_mode(core):
    """The Phase-1a Critical, at the pb leaf: a boolean producer (update_mode
    'replace' but states_own_rule False) into a const store IS a shift;
    overwrite/const/quote producers state their own rule and never shift."""
    assert list(wc.iter_shifts(core.access('boolean'), core.access('const[boolean]'))) \
        == [((), 'replace', 'keep')]
    for own in ('overwrite[float]', 'const[float]', 'quote'):
        assert list(wc.iter_shifts(core.access(own), core.access('const[float]'))) == []

"""Phase 4: the wiring check re-runs when a structural update adds edges, so a
process or step added mid-run (a division daughter, an ``_add``-ed agent) is
covered by the same check as the genesis wiring.

Before Phase 4 the check ran once at build; structural additions were unchecked
(wire_check.py's own caveat: "Edges added later by a structural update are not
covered"). These tests pin that a shift introduced by an added subtree is
detected in ``record`` mode and raised in ``raise`` mode, and that ``off`` (the
default) stays silent and zero-cost.
"""
import pytest

from process_bigraph import allocate_core, Composite
from process_bigraph.composite import Step, Process
from process_bigraph.wire_check import WireSemanticsError


class Writer(Step):
    def inputs(self):
        return {'src': 'float'}

    def outputs(self):
        return {'shared': 'float'}

    def update(self, state):
        return {'shared': state['src'] * 2.0}


class Reader(Step):
    # a plain float reader: the store stays float, so the genesis cell is clean.
    def inputs(self):
        return {'shared': 'float'}

    def outputs(self):
        return {'sink': 'float'}

    def update(self, state):
        return {'sink': state['shared']}


class OverwriteReader(Step):
    # an overwrite input forces the shared store to replace, so Writer's plain
    # float (add) output is silently overwritten -> a #319 shift at 'shared'.
    def inputs(self):
        return {'shared': 'overwrite[float]'}

    def outputs(self):
        return {}

    def update(self, state):
        return {}


def _clean_cell(src=5.0):
    # writer float -> float store <- float reader: no shift.
    return {
        'src': src, 'shared': 0.0, 'sink': 0.0,
        'writer': {'_type': 'step', 'address': 'local:Writer',
                   'inputs': {'src': ['src']}, 'outputs': {'shared': ['shared']}},
        'reader': {'_type': 'step', 'address': 'local:Reader',
                   'inputs': {'shared': ['shared']}, 'outputs': {'sink': ['sink']}},
    }


def _shifting_cell(src=5.0):
    # writer float -> store an overwrite reader forces to replace: a shift.
    return {
        'src': src, 'shared': 0.0,
        'writer': {'_type': 'step', 'address': 'local:Writer',
                   'inputs': {'src': ['src']}, 'outputs': {'shared': ['shared']}},
        'ovr': {'_type': 'step', 'address': 'local:OverwriteReader',
                'inputs': {'shared': ['shared']}, 'outputs': {}},
    }


class Adder(Process):
    """Adds one cell on the first update, then idles. ``config['clean']`` adds a
    clean cell instead of a shifting one."""
    config_schema = {'clean': 'boolean'}

    def inputs(self):
        return {'agents': {'_type': 'map', '_value': 'node'}}

    def outputs(self):
        return {'agents': {'_type': 'map', '_value': 'node'}}

    def update(self, state, interval):
        if getattr(self, '_added', False):
            return {}
        self._added = True
        cell = _clean_cell() if self.config.get('clean') else _shifting_cell()
        return {'agents': {'_add': [('new', cell)]}}


def _core():
    core = allocate_core()
    core.register_link('Writer', Writer)
    core.register_link('Reader', Reader)
    core.register_link('OverwriteReader', OverwriteReader)
    core.register_link('Adder', Adder)
    return core


def _composite(mode, clean=False):
    # a clean genesis cell (so added subtrees realize + index), plus an Adder
    # that adds a shifting (or, with clean=True, a clean) cell mid-run.
    return Composite({'state': {
        'agents': {'a0': _clean_cell()},
        'adder': {'_type': 'process', 'address': 'local:Adder',
                  'config': {'clean': clean},
                  'interval': 1.0, 'inputs': {'agents': ['agents']},
                  'outputs': {'agents': ['agents']}},
    }, 'check_wires': mode}, core=_core())


def test_structural_add_is_rechecked_in_record_mode():
    comp = _composite('record')
    assert comp.wire_shifts == []                      # genesis is clean
    comp.run(3.0)
    assert 'new' in comp.state['agents']               # the cell was added
    assert ('agents', 'new', 'shared') in {s.store for s in comp.wire_shifts}


def test_structural_add_raises_in_raise_mode():
    comp = _composite('raise')
    assert comp.wire_shifts == []                      # genesis is clean -> build OK
    with pytest.raises(WireSemanticsError):
        comp.run(3.0)                                  # the added shift fails loud


def test_structural_add_is_silent_in_off_mode():
    comp = _composite('off')
    comp.run(3.0)                                       # no check, no raise
    assert 'new' in comp.state['agents']
    assert comp.wire_shifts == []


def test_clean_structural_add_is_not_flagged_in_raise_mode():
    # a well-coupled added cell must not spuriously fail the re-check
    comp = _composite('raise', clean=True)
    comp.run(3.0)
    assert 'new' in comp.state['agents']
    assert comp.wire_shifts == []


def _composite_persistent_shift(mode):
    # a persistent top-level shift (tshared), a clean genesis cell so added
    # subtrees realize, and an Adder that adds a clean cell mid-run.
    return Composite({'state': {
        'tsrc': 5.0, 'tshared': 0.0,
        'twriter': {'_type': 'step', 'address': 'local:Writer',
                    'inputs': {'src': ['tsrc']}, 'outputs': {'shared': ['tshared']}},
        'tovr': {'_type': 'step', 'address': 'local:OverwriteReader',
                 'inputs': {'shared': ['tshared']}, 'outputs': {}},
        'agents': {'a0': _clean_cell()},
        'adder': {'_type': 'process', 'address': 'local:Adder',
                  'config': {'clean': True}, 'interval': 1.0,
                  'inputs': {'agents': ['agents']}, 'outputs': {'agents': ['agents']}},
    }, 'check_wires': mode}, core=_core())


def test_record_mode_does_not_reemit_an_unchanged_shift():
    # the re-check reports only NEW hazards: a persistent shift present since
    # build is not re-emitted each time a (clean) structural update re-audits.
    from process_bigraph import events

    class _Sink:
        def __init__(self):
            self.events = []

        def emit(self, event):
            self.events.append(event)

    sink = _Sink()
    events.set_emitter(events.EventEmitter([sink], heartbeat_s=0))
    try:
        comp = _composite_persistent_shift('record')
        comp.run(3.0)
    finally:
        events.set_emitter(None)

    shift_events = [e for e in sink.events if e.get('event') == 'wire.shift']
    assert len(shift_events) == 1                       # emitted at build, not re-emitted
    assert ('tshared',) in {s.store for s in comp.wire_shifts}  # still tracked

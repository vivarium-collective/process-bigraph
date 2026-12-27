"""Regression: a structurally `_add`-ed agent's internal Step writes must
persist and be visible to sibling Steps in the same subtree.

Reproduces the viva-ecoli-core post-division daughter deadlock: after a
Step emits ``{'agents': {'_add': [(id, cell)]}}`` mid-run, the new cell's
producer Step (writer) computes a value and writes it to a shared store,
but the consumer Step (reader) in the same cell reads the pre-write value
(None/default) — the write never lands in the store the reader reads.
"""
import inspect
import sys

import pytest

from bigraph_schema import allocate_core
from process_bigraph.composite import Process, Step, Composite


class Writer(Step):
    """Producer: shared := src * 2 (the allocator shape)."""
    def inputs(self):
        return {'src': 'float'}

    def outputs(self):
        return {'shared': 'float'}

    def update(self, state):
        return {'shared': state['src'] * 2.0}


class Reader(Step):
    """Consumer: sink := shared (the evolver shape — must see Writer's write)."""
    def inputs(self):
        return {'shared': 'float'}

    def outputs(self):
        return {'sink': 'float'}

    def update(self, state):
        return {'sink': state['shared']}


def _cell(src=5.0):
    """A raw cell declaration: two stores + a producer/consumer Step pair."""
    return {
        'src': src,
        'shared': 0.0,
        'sink': 0.0,
        'writer': {
            '_type': 'step', 'address': 'local:Writer',
            'inputs': {'src': ['src']}, 'outputs': {'shared': ['shared']}},
        'reader': {
            '_type': 'step', 'address': 'local:Reader',
            'inputs': {'shared': ['shared']}, 'outputs': {'sink': ['sink']}},
    }


class Adder(Process):
    """Adds one new agent on the first update, then idles."""
    def inputs(self):
        return {'agents': {'_type': 'map', '_value': 'node'}}

    def outputs(self):
        return {'agents': {'_type': 'map', '_value': 'node'}}

    def update(self, state, interval):
        if getattr(self, '_added', False):
            return {}
        self._added = True
        return {'agents': {'_add': [('new', _cell(src=5.0))]}}


@pytest.fixture
def core():
    return allocate_core(top=dict(inspect.getmembers(sys.modules[__name__])))


def test_genesis_cell_reader_sees_writer(core):
    """Baseline: a cell present at genesis wires producer->consumer correctly."""
    comp = Composite({'state': {
        'agents': {'a0': _cell(src=5.0)},
    }}, core=core)
    comp.run(1.0)
    assert comp.state['agents']['a0']['shared'] == 10.0
    assert comp.state['agents']['a0']['sink'] == 10.0


def test_added_cell_reader_sees_writer(core):
    """The bug: a cell added mid-run via _add must wire the same way."""
    comp = Composite({'state': {
        'agents': {'a0': _cell(src=5.0)},
        'adder': {
            '_type': 'process', 'address': 'local:Adder',
            'config': {}, 'interval': 1.0,
            'inputs': {'agents': ['agents']},
            'outputs': {'agents': ['agents']}},
    }}, core=core)
    comp.run(3.0)
    assert 'new' in comp.state['agents'], "new agent was not added"
    new = comp.state['agents']['new']
    assert new['shared'] == 10.0, f"writer's write did not persist: shared={new['shared']}"
    assert new['sink'] == 10.0, f"reader did not see writer's write: sink={new['sink']}"
    # The pre-existing genesis cell must be unaffected (no spurious re-fire).
    assert comp.state['agents']['a0']['shared'] == 10.0
    assert comp.state['agents']['a0']['sink'] == 10.0


class Ticker(Process):
    """Drives global progress so a Step can be triggered each tick."""
    def inputs(self):
        return {'t': 'float'}

    def outputs(self):
        return {'t': 'float'}

    def update(self, state, interval):
        return {'t': state['t'] + 1.0}


class DividerStep(Step):
    """Adds a cell via _add from inside a STEP (the viva division shape:
    the structural update flows through run_steps, not advance_tick)."""
    def inputs(self):
        return {'t': 'float', 'agents': {'_type': 'map', '_value': 'node'}}

    def outputs(self):
        return {'agents': {'_type': 'map', '_value': 'node'}}

    def update(self, state):
        if getattr(self, '_done', False) or state['t'] < 1.0:
            return {}
        self._done = True
        return {'agents': {'_add': [('new', _cell(src=5.0))]}}


def test_step_added_cell_reader_sees_writer(core):
    """Viva's case: a Step (not a Process) emits the _add. The daughter's
    internal producer/consumer steps must still fire and wire correctly."""
    comp = Composite({'state': {
        't': 0.0,
        'agents': {'a0': _cell(src=5.0)},
        'ticker': {
            '_type': 'process', 'address': 'local:Ticker',
            'config': {}, 'interval': 1.0,
            'inputs': {'t': ['t']}, 'outputs': {'t': ['t']}},
        'divider': {
            '_type': 'step', 'address': 'local:DividerStep',
            'inputs': {'t': ['t'], 'agents': ['agents']},
            'outputs': {'agents': ['agents']}},
    }}, core=core)
    comp.run(3.0)
    assert 'new' in comp.state['agents'], "new agent was not added"
    new = comp.state['agents']['new']
    assert new['shared'] == 10.0, f"writer's write did not persist: shared={new['shared']}"
    assert new['sink'] == 10.0, f"reader did not see writer's write: sink={new['sink']}"
    # Genesis cell unaffected.
    assert comp.state['agents']['a0']['shared'] == 10.0
    assert comp.state['agents']['a0']['sink'] == 10.0

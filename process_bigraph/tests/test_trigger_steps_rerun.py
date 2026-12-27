"""Regression tests for issue #296.

Steps run by ``trigger_steps`` (and by ``run_steps_on_init``) used to leave the
ready-step queue (``self.to_run``) populated after draining it. The next
``run()`` opens with ``run_step_network()``, which re-fired that stale layer at
the unchanged ``global_time`` — so an accumulating step fired one extra time per
``run()`` boundary and an emitter recorded a duplicate row there. Results then
depended on how a simulation was split into ``run()`` calls:

    run(4) once : step firings = 5, emitted times = [0, 1, 2, 3, 4]
    run(1) x 4  : step firings = 8, emitted times = [0, 1, 1, 2, 2, 3, 3, 4]
    run(2) x 2  : step firings = 6, emitted times = [0, 1, 2, 2, 3, 4]

These tests assert chunking-invariance: ``run(N)`` once equals N x ``run(1)`` in
both step firings and emitted rows.
"""

import pytest

from process_bigraph import (
    Composite,
    Process,
    Step,
    allocate_core,
    gather_emitter_results,
)
from process_bigraph.emitter import RAMEmitter


class _Grow(Process):
    config_schema = {'rate': {'_type': 'float', '_default': 1.0}}

    def inputs(self):
        return {'x': 'float'}

    def outputs(self):
        return {'x': 'float'}

    def update(self, state, interval):
        return {'x': self.config['rate'] * interval}


class _CountFirings(Step):
    def inputs(self):
        return {'x': 'float'}

    def outputs(self):
        # float default apply = add, so the store accumulates one per firing.
        return {'fired': 'float'}

    def update(self, state):
        return {'fired': 1.0}


def _build():
    core = allocate_core()
    core.register_link('Grow', _Grow)
    core.register_link('CountFirings', _CountFirings)
    core.register_link('ram-emitter', RAMEmitter)
    state = {
        'x': 0.0,
        'fired': 0.0,
        'grow': {
            '_type': 'process', 'address': 'local:Grow', 'interval': 1.0,
            'inputs': {'x': ['x']}, 'outputs': {'x': ['x']}},
        'count': {
            '_type': 'step', 'address': 'local:CountFirings',
            'inputs': {'x': ['x']}, 'outputs': {'fired': ['fired']}},
        'emitter': {
            '_type': 'step', 'address': 'local:ram-emitter',
            'config': {'emit': {'x': 'float', 'global_time': 'float'}},
            'inputs': {'x': ['x'], 'global_time': ['global_time']}},
    }
    return Composite({'state': state}, core=core)


def _run_chunks(chunks):
    comp = _build()
    for c in chunks:
        comp.run(c)
    rows = gather_emitter_results(comp)[('emitter',)]
    return {
        'x': comp.state['x'],
        'firings': comp.state['fired'],
        'times': [r['global_time'] for r in rows],
        'to_run_after': list(comp.to_run),
    }


@pytest.mark.parametrize('chunks', [[4], [1, 1, 1, 1], [2, 2], [1, 3], [3, 1]])
def test_run_is_chunking_invariant(chunks):
    """Total span of 4 produces the same result however it is chunked."""
    result = _run_chunks(chunks)
    assert result['x'] == 4.0
    assert result['firings'] == 5.0
    assert result['times'] == [0.0, 1.0, 2.0, 3.0, 4.0]


def test_run_n_equals_n_run_one():
    """run(N) once == N x run(1), exactly, in firings and emitted rows."""
    whole = _run_chunks([4])
    split = _run_chunks([1, 1, 1, 1])
    assert whole['firings'] == split['firings']
    assert whole['times'] == split['times']
    assert whole['x'] == split['x']


def test_to_run_drained_after_run():
    """The ready-step queue must be empty between run() calls — a non-empty
    queue is exactly what the next run() would re-fire (issue #296)."""
    comp = _build()
    comp.run(1)
    assert comp.to_run == []
    comp.run(1)
    assert comp.to_run == []

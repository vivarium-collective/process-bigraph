"""Chunking invariance (issue #240).

For a composite with processes on unequal intervals, ``run(T)`` once must
give the same trajectory as any sequence of smaller ``run(dt)`` calls summing
to ``T``. The read-at-start (§3.8.6) contract makes ``run(T)`` the reference:
it has no chunk boundaries, so no process ever re-reads its inputs mid-interval.

The bug was that an overrunning process (its next interval reaching past the
current ``run()`` window) discarded its start-of-interval input read and
re-read at the next boundary, so a chunked run drifted from the whole run.
"""
from process_bigraph import Composite, allocate_core
from process_bigraph.composite import Process


class _X(Process):
    """x += 0.5 (y - x) each interval of 1."""

    def inputs(self):
        return {'x': 'float', 'y': 'float'}

    def outputs(self):
        return {'x': 'float'}

    def update(self, state, interval):
        return {'x': 0.5 * (state['y'] - state['x'])}


class _Y(Process):
    """y += 0.25 (x - y) each interval of 2 — the overrunning process."""

    def inputs(self):
        return {'x': 'float', 'y': 'float'}

    def outputs(self):
        return {'y': 'float'}

    def update(self, state, interval):
        return {'y': 0.25 * (state['x'] - state['y'])}


def _document():
    return {
        'x': 1.0,
        'y': 0.0,
        'px': {
            '_type': 'process',
            'address': 'local:!process_bigraph.tests.test_chunking_invariance._X',
            'config': {},
            'inputs': {'x': ['x'], 'y': ['y']},
            'outputs': {'x': ['x']},
            'interval': 1.0,
        },
        'py': {
            '_type': 'process',
            'address': 'local:!process_bigraph.tests.test_chunking_invariance._Y',
            'config': {},
            'inputs': {'x': ['x'], 'y': ['y']},
            'outputs': {'y': ['y']},
            'interval': 2.0,
        },
    }


def _run_chunked(total, dt):
    c = Composite({'state': _document()}, core=allocate_core())
    t = 0.0
    while t < total - 1e-12:
        c.run(dt)
        t += dt
    return c.state['x'], c.state['y']


def test_run_is_invariant_to_chunking():
    whole = _run_chunked(4.0, 4.0)
    quarters = _run_chunked(4.0, 1.0)
    halves = _run_chunked(4.0, 2.0)
    assert whole == quarters == halves, (
        f'chunking changed the trajectory: whole={whole} '
        f'quarters={quarters} halves={halves}')


def test_read_at_start_ground_truth():
    # run(4) once is the read-at-start reference trajectory.
    x, y = _run_chunked(4.0, 4.0)
    assert abs(x - 0.25) < 1e-12
    assert abs(y - 0.25) < 1e-12

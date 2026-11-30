"""Engine-level observability (``process_bigraph.events``).

The invariant every test here protects, stated once: enabling instrumentation
adds output and never changes a simulation's result or exception type.
"""
import json
import sys
import types

import numpy as np
import pytest

from process_bigraph import Composite, allocate_core, events
from process_bigraph.composite import Process, Step


# ---------------------------------------------------------------------------
# fixtures
# ---------------------------------------------------------------------------

def _increaser(rate=0.1):
    return {
        '_type': 'process',
        'address': 'local:IncreaseProcess',
        'config': {'rate': rate},
        'inputs': {'level': ['level']},
        'outputs': {'level': ['level']},
    }


def _two_increasers():
    return {'a': _increaser(1.0), 'b': _increaser(0.2), 'level': 1.0}


class _Boom(Process):
    """Raises a distinctive exception once ``global_time`` passes ``at``."""
    config_schema = {'at': 'float'}

    def inputs(self):
        return {'level': 'float', 'global_time': 'float'}

    def outputs(self):
        return {'level': 'float'}

    def update(self, state, interval):
        if state['global_time'] >= self.config['at']:
            raise ZeroDivisionError('boom at %s' % state['global_time'])
        return {'level': 1.0}


class _RaisingSink(events.EventSink):
    def __init__(self):
        self.calls = 0

    def emit(self, event):
        self.calls += 1
        raise IOError('disk on fire')


class _ListSink(events.EventSink):
    def __init__(self):
        self.events = []

    def emit(self, event):
        self.events.append(event)


@pytest.fixture(autouse=True)
def _silent_emitter():
    """Every test starts from the library default (no sinks) and leaves it so."""
    events.set_emitter(None)
    yield
    events.set_emitter(None)


def _lines(capsys):
    out = capsys.readouterr().out
    return [json.loads(line) for line in out.splitlines() if line.startswith('{')]


def _boom_state(at=2.0):
    return {
        'boom': {'_type': 'process', 'address': 'local:!process_bigraph.tests.test_events._Boom',
                 'config': {'at': at}, 'interval': 1.0,
                 'inputs': {'level': ['level'], 'global_time': ['global_time']},
                 'outputs': {'level': ['level']}},
        'level': 0.0,
    }


# ---------------------------------------------------------------------------
# defaults and sinks
# ---------------------------------------------------------------------------

def test_events_off_by_default_emits_nothing(capsys, monkeypatch):
    monkeypatch.delenv('PBG_EVENT_SINKS', raising=False)
    sim = Composite({'state': _two_increasers()}, core=allocate_core())
    sim.run(3.0)
    assert not events.get_emitter().enabled
    assert _lines(capsys) == []


def test_stdout_sink_emits_run_start_and_run_end_with_baggage(capsys):
    events.configure('stdout', env={
        'PBG_TRACE_BAGGAGE': json.dumps({'experiment': 'exp-1', 'replicate': 3, 'stage': 'pilot'}),
        'PBG_EVENT_TAGS': json.dumps({'backend': 'test'}),
        'PBG_EVENT_HEARTBEAT_S': '3600'})
    sim = Composite({'state': _two_increasers()}, core=allocate_core())
    sim.run(3.0)
    recs = _lines(capsys)
    names = [r['event'] for r in recs]
    assert names[0] == 'run.start' and names[-1] == 'run.end'
    assert 'tick' not in names[1:-1] or names.count('tick') == 1   # first tick only
    for r in recs:
        assert r['v'] == events.SCHEMA_VERSION
        assert isinstance(r['component'], str) and r['component'] == 'process_bigraph'
        assert r['baggage'] == {'experiment': 'exp-1', 'replicate': 3, 'stage': 'pilot'}   # opaque
        assert r['tags'] == {'backend': 'test'}
        # the wire schema, frozen: engine fields + three opaque maps, nothing else
        assert set(r) == {'v', 'ts', 'seq', 'source', 'component', 'event', 'level',
                          'trace_id', 'span_id', 'parent_span_id', 'global_time', 'wall_time',
                          'baggage', 'tags', 'payload'}
        assert len(r['trace_id']) == 32
    end = recs[-1]['payload']
    assert end['status'] == 'ok' and recs[-1]['global_time'] == 3.0
    assert end['total'] >= end['process_time'] >= 0.0


def test_heartbeat_is_wall_clock_throttled(capsys):
    events.configure('stdout', env={'PBG_EVENT_HEARTBEAT_S': '0'})
    sim = Composite({'state': _two_increasers()}, core=allocate_core())
    sim.run(3.0)
    every = [r for r in _lines(capsys) if r['event'] == 'tick']
    assert len(every) >= 3
    assert [r['global_time'] for r in every][:3] == [0.0, 1.0, 2.0]
    assert every[-1]['payload']['ticks_total'] == len(every)

    events.configure('stdout', env={'PBG_EVENT_HEARTBEAT_S': '3600'})
    sim = Composite({'state': _two_increasers()}, core=allocate_core())
    sim.run(3.0)
    rare = [r for r in _lines(capsys) if r['event'] == 'tick']
    assert len(rare) == 1           # the first tick always reports, then silence


def test_exception_event_names_process_and_reraises_original_type(capsys):
    events.configure('stdout', env={'PBG_EVENT_HEARTBEAT_S': '3600'})
    sim = Composite({'state': _boom_state(at=2.0)}, core=allocate_core())
    with pytest.raises(ZeroDivisionError) as raised:
        sim.run(5.0)
    exc = raised.value
    assert exc.pbg_context['path'] == 'boom'
    assert exc.pbg_context['global_time'] == 2.0
    assert exc.pbg_context['cls'] == '_Boom'
    recs = _lines(capsys)
    ev = [r for r in recs if r['event'] == 'process.exception']
    assert len(ev) == 1
    p = ev[0]['payload']
    assert p['exc_type'] == 'ZeroDivisionError'
    assert p['path'] == 'boom' and p['is_step'] is False and p['interval'] == 1.0
    assert p['state_summary']['level'] == 2.0
    end = [r for r in recs if r['event'] == 'run.end'][0]
    assert end['payload']['status'] == 'error'
    assert end['level'] == 'error'
    assert 'ZeroDivisionError' in end['payload']['error']


def test_a_raising_sink_never_breaks_the_sim():
    bad = _RaisingSink()
    good = _ListSink()
    events.set_emitter(events.EventEmitter([bad, good], heartbeat_s=0))
    sim = Composite({'state': _two_increasers()}, core=allocate_core())
    sim.run(3.0)                                  # no exception
    assert bad.calls == 1                         # disabled after the first failure
    errors = [e for e in good.events if e['event'] == 'sink.error']
    assert len(errors) == 1 and errors[0]['payload']['sink'] == '_RaisingSink'
    assert [e['event'] for e in good.events][-1] == 'run.end'


def test_sink_resolution_registry_entry_point_and_module_attr(monkeypatch, tmp_path):
    seen = {}

    def factory(spec):
        seen['spec'] = spec
        return _ListSink()
    events.register_sink_factory('demo', factory)
    assert isinstance(events.resolve_sink('demo://bucket/prefix'), _ListSink)
    assert seen['spec'] == 'demo://bucket/prefix'

    # entry point group
    class _EP:
        name = 'ep'

        @staticmethod
        def load():
            return lambda spec: _ListSink()

    class _EPs:
        def select(self, group):
            return [_EP()] if group == events.ENTRY_POINT_GROUP else []
    import importlib.metadata as md
    monkeypatch.setattr(md, 'entry_points', lambda: _EPs())
    assert isinstance(events.resolve_sink('ep:anything'), _ListSink)

    # module:attr
    mod = types.ModuleType('pbg_test_sink_mod')
    mod.make = lambda spec: _ListSink()
    monkeypatch.setitem(sys.modules, 'pbg_test_sink_mod', mod)
    assert isinstance(events.resolve_sink('pbg_test_sink_mod:make'), _ListSink)

    # builtins + unknown
    assert isinstance(events.resolve_sink('stdout'), events.StdoutSink)
    fs = events.resolve_sink(f'file:{tmp_path}/e.jsonl')
    assert isinstance(fs, events.FileSink)
    fs.close()
    with pytest.warns(UserWarning, match='dropping sink'):
        assert events.resolve_sink('nope:x') is None
    assert events.resolve_sink('none') is None


def test_add_sink_and_remove_sink_are_public(capsys):
    """An embedder attaches a destination after configure() without touching
    ``_sinks``; adding the same instance twice is a no-op; removing it
    silences the emitter again."""
    class Collect(events.EventSink):
        def __init__(self):
            self.events = []

        def emit(self, event):
            self.events.append(event)

    em = events.configure('none', env={'PBG_EVENT_HEARTBEAT_S': '3600'})
    assert not em.enabled
    sink = Collect()
    assert em.add_sink(sink) is em
    em.add_sink(sink)                       # idempotent per instance
    assert em.enabled
    em.event('caller.ping', component='caller')
    assert [e['event'] for e in sink.events] == ['caller.ping']
    em.remove_sink(sink)
    em.remove_sink(sink)                    # absent: no-op
    assert not em.enabled
    em.event('caller.ping', component='caller')
    assert len(sink.events) == 1
    assert _lines(capsys) == []


def test_file_sink_and_deprecated_aliases(tmp_path, capsys):
    trace = tmp_path / 'trace.jsonl'
    em = events.configure(env={'PROCESS_BIGRAPH_TRACE_FILE': str(trace),
                               'PROCESS_BIGRAPH_PROFILE_PROCESSES': '1',
                               'PBG_EVENT_HEARTBEAT_S': '3600'})
    assert em.detail_invoke and em.detail_timing
    sim = Composite({'state': _two_increasers()}, core=allocate_core())
    sim.run(2.0)
    em.flush()
    recs = [json.loads(line) for line in trace.read_text().splitlines()]
    assert any(r['event'] == 'process.invoke' and r['payload']['path'] in ('a', 'b') for r in recs)
    assert [r for r in recs if r['event'] == 'run.end'][0]['payload']['top5']
    assert _lines(capsys) == []          # nothing leaked to stdout


# ---------------------------------------------------------------------------
# trace / span context
# ---------------------------------------------------------------------------

def test_traceparent_parsed_and_stamped_on_every_event(capsys):
    trace = 'a' * 32
    parent = 'b' * 16
    events.configure('stdout', env={'PBG_TRACEPARENT': f'00-{trace}-{parent}-01',
                                    'PBG_EVENT_HEARTBEAT_S': '3600'})
    sim = Composite({'state': _two_increasers()}, core=allocate_core())
    sim.run(1.0)
    recs = _lines(capsys)
    assert recs and all(r['trace_id'] == trace for r in recs)
    assert all(r['parent_span_id'] == parent for r in recs)   # no run span without detail=spans
    assert events.parse_traceparent(f'{trace}-{parent}') == (trace, parent)
    assert events.parse_traceparent('garbage') is None


def test_spans_nest_and_span_end_carries_start_ts(capsys):
    events.configure('stdout', env={'PBG_EVENT_DETAIL': 'spans', 'PBG_EVENT_HEARTBEAT_S': '3600'})
    em = events.get_emitter()
    with em.span('task', name='t'):
        outer = em.current_context()
        sim = Composite({'state': _two_increasers()}, core=allocate_core())
        sim.run(1.0)
    recs = _lines(capsys)
    starts = [r for r in recs if r['event'] == 'span.start']
    ends = [r for r in recs if r['event'] == 'span.end']
    assert [s['payload']['name'] for s in starts] == ['task', 'run']
    run_start = starts[1]
    assert run_start['parent_span_id'] == outer.span_id
    run_end = [e for e in ends if e['payload']['name'] == 'run'][0]
    assert run_end['payload']['start_ts'] == run_start['payload']['start_ts']
    assert run_end['payload']['duration_s'] >= 0 and run_end['payload']['status'] == 'ok'
    # events inside the run carry the run span
    assert [r for r in recs if r['event'] == 'run.end'][0]['span_id'] == run_start['span_id']
    assert em.current_context() is None            # restored after the task span


def test_baggage_and_tags_accept_w3c_key_value_form_and_stay_opaque():
    """Launchers render env through ``docker --env`` (no quotes/whitespace),
    so the primary form is W3C baggage; JSON stays accepted for convenience.
    The engine interprets no key and coerces no value: W3C baggage is
    string-to-string on the wire, so ``replicate=3`` arrives as ``'3'`` and
    the consumer decides what it is."""
    em = events.configure(env={
        'PBG_TRACE_BAGGAGE': 'experiment=exp-1,label=dry%20run,replicate=3,stage=pilot,id=007',
        'PBG_EVENT_TAGS': 'backend=local,job=abc-123;prop=ignored,attempt=2',
        'PBG_TRACEPARENT': '00-' + '0123456789abcdef' * 2 + '-' + 'fedcba9876543210' + '-01'})
    assert em.baggage == {'experiment': 'exp-1', 'label': 'dry run', 'replicate': '3',
                          'stage': 'pilot', 'id': '007'}
    assert em.tags == {'backend': 'local', 'job': 'abc-123', 'attempt': '2'}
    assert em.trace_id == '0123456789abcdef' * 2 and em.root_span_id == 'fedcba9876543210'
    assert events.parse_baggage('{"a": "1", "b": 2}') == {'a': '1', 'b': 2}   # JSON scalars kept as parsed
    assert events.parse_baggage('') == {} and events.parse_baggage('novalue,=x') == {}
    assert events.parse_baggage('{not json') == {}                      # never raises
    # bind() adds/overwrites/removes, any key, any scalar
    em.bind(stage='done', extra=7, id=None)
    assert em.baggage == {'experiment': 'exp-1', 'label': 'dry run', 'replicate': '3',
                          'stage': 'done', 'extra': 7}


def test_local_run_mints_trace_id_when_no_traceparent():
    em = events.configure(env={})
    assert len(em.trace_id) == 32 and em.root_span_id is None
    tp = em.current_traceparent()
    assert tp.startswith('00-' + em.trace_id + '-')


def test_span_context_survives_the_parallel_layer():
    sink = _ListSink()
    events.set_emitter(events.EventEmitter([sink], heartbeat_s=3600, detail=('spans', 'invoke')))
    state = _two_increasers()
    sim = Composite({'state': state, 'parallel_processes': True}, core=allocate_core())
    assert sim._parallel_processes
    sim.run(2.0)
    run_span = [e for e in sink.events if e['event'] == 'span.start'][0]['span_id']
    invokes = [e for e in sink.events if e['event'] == 'process.invoke']
    assert len(invokes) >= 2
    assert all(e['span_id'] == run_span for e in invokes)


def test_tree_reconstructable_from_jsonl(capsys):
    events.configure('stdout', env={'PBG_EVENT_DETAIL': 'spans', 'PBG_EVENT_HEARTBEAT_S': '3600'})
    em = events.get_emitter()
    with em.span('task'):
        for _ in range(2):
            Composite({'state': _two_increasers()}, core=allocate_core()).run(1.0)
    recs = _lines(capsys)

    # A 20-line reference reconstructor: spans from span.start/span.end, events
    # attached to their span_id, children by parent_span_id. It reads only the
    # engine's own fields; whatever a caller put in baggage rides along unread.
    spans, children = {}, {}
    for r in recs:
        if r['event'] == 'span.start':
            spans[r['span_id']] = {'name': r['payload']['name'], 'parent': r['parent_span_id'],
                                   'events': [], 'end': None}
            children.setdefault(r['parent_span_id'], []).append(r['span_id'])
    for r in recs:
        if r['event'] == 'span.end':
            spans[r['span_id']]['end'] = r['payload']
        elif r['event'] != 'span.start' and r['span_id'] in spans:
            spans[r['span_id']]['events'].append(r['event'])
    roots = [sid for sid, s in spans.items() if s['parent'] not in spans]
    assert len(roots) == 1 and spans[roots[0]]['name'] == 'task'
    kids = children[roots[0]]
    assert [spans[k]['name'] for k in kids] == ['run', 'run']
    for k in kids:
        assert spans[k]['events'][0] == 'run.start' and spans[k]['events'][-1] == 'run.end'
        assert spans[k]['end']['status'] == 'ok'


# ---------------------------------------------------------------------------
# summaries
# ---------------------------------------------------------------------------

def test_summarize_state_flags_nan_and_negatives():
    s = events.summarize_state({
        'bulk': np.array([1.0, -2.0, np.nan]),
        'counts': np.array([3, 4], dtype=int),
        'nested': {'x': {'y': 1}},
        'text': 'ok',
    })
    assert s['bulk']['nan_count'] == 1 and s['bulk']['neg_count'] == 1
    assert s['bulk']['min'] == -2.0 and s['bulk']['max'] == 1.0
    assert s['counts']['neg_count'] == 0 and s['counts']['nan_count'] == 0
    assert s['nested'] == {'x': {'y': 1}}
    assert s['text'] == 'ok'
    # never raises on odd input
    assert events.summarize_state(object()).startswith('<')


def test_exception_record_carries_engine_context_and_baggage():
    events.configure(env={'PBG_TRACE_BAGGAGE': 'experiment=exp-1'})
    sim = Composite({'state': _boom_state(at=1.0)}, core=allocate_core())
    with pytest.raises(ZeroDivisionError) as raised:
        sim.run(3.0)
    rec = events.exception_record(raised.value, task='t')
    assert rec['exc_type'] == 'ZeroDivisionError'
    assert rec['pbg_context']['path'] == 'boom' and rec['task'] == 't'
    assert rec['baggage'] == {'experiment': 'exp-1'}
    assert 'ZeroDivisionError' in rec['traceback_tail']


# ---------------------------------------------------------------------------
# the invariant
# ---------------------------------------------------------------------------

def test_instrumentation_does_not_change_results(tmp_path):
    events.set_emitter(None)
    off = Composite({'state': _two_increasers()}, core=allocate_core())
    off.run(10.0)
    off_state = json.dumps(off.serialize_state(), sort_keys=True, default=str)

    events.configure(f'stdout,file:{tmp_path}/e.jsonl',
                     env={'PBG_EVENT_DETAIL': 'timing,invoke,spans', 'PBG_EVENT_HEARTBEAT_S': '0'})
    on = Composite({'state': _two_increasers()}, core=allocate_core())
    on.run(10.0)
    on_state = json.dumps(on.serialize_state(), sort_keys=True, default=str)
    events.get_emitter().close()
    assert on_state == off_state
    assert on.state['level'] == off.state['level']
    assert (tmp_path / 'e.jsonl').read_text().count('"process.invoke"') >= 20


# ---------------------------------------------------------------------------
# Ray runtime (optional dependency)
# ---------------------------------------------------------------------------

def test_ray_batch_update_error_names_the_proc_id():
    pytest.importorskip('ray')
    from process_bigraph.protocols import ray as ray_protocol
    actor_cls = ray_protocol._batch_actor_class()
    plain = getattr(getattr(actor_cls, '__ray_metadata__', None), 'modified_class', None) or actor_cls
    actor = plain.__new__(plain)

    class _Bad:
        def update(self, inputs, interval):
            raise ValueError('boom')
    actor.composites = {7: _Bad()}
    with pytest.raises(RuntimeError, match=r'proc_id=7 class=_Bad .*ValueError: boom'):
        actor.batch_update([(7, {})], 1.0)


# ---------------------------------------------------------------------------
# contract examples: the engine's own toy composites, events on
# ---------------------------------------------------------------------------

def _loud(capsys_env=None, **extra_env):
    env = {'PBG_EVENT_DETAIL': 'timing,invoke,spans', 'PBG_EVENT_HEARTBEAT_S': '0'}
    env.update(extra_env)
    return events.configure('stdout', env=env)


def _grow_divide_composite(core):
    from process_bigraph.processes.growth_division import grow_divide_agent
    grow_divide = grow_divide_agent({'grow': {'rate': 0.03}}, {}, ['environment', '0'])
    return Composite({
        'state': {'environment': {'0': {'mass': 1.0, 'grow_divide': grow_divide}}},
        'bridge': {'inputs': {'environment': ['environment']}}},
        core=core)


def test_contract_two_increasers_stream(capsys):
    """run_start -> tick... -> run_end, invoke per process per tick, one run span."""
    _loud()
    sim = Composite({'state': _two_increasers()}, core=allocate_core())
    sim.run(3.0)
    names = [r['event'] for r in _lines(capsys)]
    assert names[:3] == ['span.start', 'run.start', 'tick']
    assert names[-2:] == ['run.end', 'span.end']
    assert names.count('tick') == 3 and names.count('process.invoke') == 6


def test_contract_grow_divide_division_is_a_structural_change(capsys):
    """The engine's own growth-division example (grow_divide_agent,
    tests.py::test_grow_divide): each division is a ``structure.changed`` between
    ticks, and the on/off states are identical."""
    core = allocate_core()
    events.set_emitter(None)
    quiet = _grow_divide_composite(core)
    quiet.update({'environment': {'0': {'mass': 1.1}}}, 50.0)
    quiet_keys = sorted(quiet.state['environment'])

    _loud(PBG_EVENT_HEARTBEAT_S='0')
    loud = _grow_divide_composite(allocate_core())
    loud.update({'environment': {'0': {'mass': 1.1}}}, 50.0)
    recs = _lines(capsys)
    names = [r['event'] for r in recs]
    assert names[0] == 'span.start' and names[1] == 'run.start'
    assert 'structure.changed' in names
    first_div = names.index('structure.changed')
    assert 'tick' in names[:first_div]                  # ticks before the first division
    assert names[-2:] == ['run.end', 'span.end']
    div = recs[first_div]
    assert div['global_time'] is not None
    assert any('environment' in p for p in div['payload']['sample_paths'])
    end = [r for r in recs if r['event'] == 'run.end'][-1]['payload']
    assert end['status'] == 'ok' and end['top5']

    assert '0_0_0_0_1' in loud.state['environment']
    assert sorted(loud.state['environment']) == quiet_keys       # invariance under events
    assert loud.state['environment']['0_0_0_0_1']['mass'] == \
        quiet.state['environment']['0_0_0_0_1']['mass']


def test_contract_gillespie_composite_stream(capsys):
    """tests.py::test_gillespie_composite with events on: steps and processes
    both appear as invokes; the emitter step is a Step (interval -1).

    The Gillespie interval is ``np.random.exponential``, so the horizon is
    seeded: unseeded, the ``event`` process fires 0..3 times in 100 time
    units and the assertion below flaked about one run in three."""
    _loud(PBG_EVENT_HEARTBEAT_S='3600')
    np.random.seed(1234)
    gillespie = Composite({
        'bridge': {'inputs': {'DNA': ['DNA'], 'mRNA': ['mRNA']},
                   'outputs': {'time': ['global_time'], 'DNA': ['DNA'], 'mRNA': ['mRNA']}},
        'state': {
            'interval': {'_type': 'step',
                         'address': 'local:!process_bigraph.experiments.minimal_gillespie.GillespieInterval',
                         'config': {'ktsc': '6e0'},
                         'inputs': {'DNA': ['DNA'], 'mRNA': ['mRNA']},
                         'outputs': {'interval': ['event', 'interval']}},
            'event': {'_type': 'process',
                      'address': 'local:!process_bigraph.experiments.minimal_gillespie.GillespieEvent',
                      'config': {'ktsc': 6e0},
                      'inputs': {'DNA': ['DNA'], 'mRNA': ['mRNA']},
                      'outputs': {'mRNA': ['mRNA']}, 'interval': '3.0'},
            'emitter': {'_type': 'step', 'address': 'local:!process_bigraph.emitter.RAMEmitter',
                        'config': {'emit': {'time': 'float', 'mRNA': 'map[float]', 'interval': 'interval'}},
                        'inputs': {'time': ['global_time'], 'mRNA': ['mRNA'],
                                   'interval': ['event', 'interval']}}}},
        core=allocate_core())
    gillespie.update({'DNA': {'A gene': 11.0, 'B gene': 5.0},
                      'mRNA': {'A mRNA': 33.0, 'B mRNA': 2.0}}, 100.0)
    recs = _lines(capsys)
    invokes = [r['payload'] for r in recs if r['event'] == 'process.invoke']
    assert {i['path'] for i in invokes} >= {'event', 'interval', 'emitter'}
    assert all(i['interval'] == -1.0 for i in invokes if i['path'] in ('interval', 'emitter'))
    assert [r['event'] for r in recs][-2:] == ['run.end', 'span.end']


def test_contract_injected_raising_process(capsys):
    """An injected process that raises mid-run: exactly one exception event with
    the process path and a state summary; the original type propagates."""
    _loud(PBG_EVENT_HEARTBEAT_S='3600')
    state = _two_increasers()
    state.update(_boom_state(at=5.0))
    sim = Composite({'state': state}, core=allocate_core())
    with pytest.raises(ZeroDivisionError):
        sim.run(10.0)
    recs = _lines(capsys)
    ex = [r for r in recs if r['event'] == 'process.exception']
    assert len(ex) == 1
    assert ex[0]['payload']['path'] == 'boom' and ex[0]['global_time'] == 5.0
    assert set(ex[0]['payload']['state_summary']) == {'level', 'global_time'}
    assert [r['event'] for r in recs][-2:] == ['run.end', 'span.end']
    assert recs[-2]['payload']['status'] == 'error'
    assert recs[-1]['payload']['status'] == 'error'


# ---------------------------------------------------------------------------
# run.start / run.end rate limit (per Composite)
#
# A protocol runtime drives one Composite.run per remote step, so an
# unthrottled pair is 2 x cells x ticks events. The contract: the first run and
# any run ending in error always emit; otherwise at most one pair per
# heartbeat_s, with the skipped runs folded into the next run.end.
# ---------------------------------------------------------------------------

def _run_events(sink):
    return [e for e in sink.events if e['event'] in ('run.start', 'run.end')]


def test_repeated_runs_emit_one_pair_not_one_per_run():
    """Ten runs on one Composite inside a single heartbeat window: one pair."""
    sink = _ListSink()
    events.set_emitter(events.EventEmitter([sink], heartbeat_s=3600))
    sim = Composite({'state': _two_increasers()}, core=allocate_core())
    for _ in range(10):
        sim.run(1.0)
    names = [e['event'] for e in _run_events(sink)]
    assert names == ['run.start', 'run.end'], names


def test_folded_runs_are_counted_and_summed_into_the_next_run_end():
    """The suppressed runs are not lost: they arrive as runs=N with summed totals."""
    sink = _ListSink()
    events.set_emitter(events.EventEmitter([sink], heartbeat_s=0))   # every run emits
    sim = Composite({'state': _two_increasers()}, core=allocate_core())
    sim.run(1.0)
    assert [e for e in _run_events(sink) if e['event'] == 'run.end'][0]['payload']['runs'] == 1

    sink2 = _ListSink()
    events.set_emitter(events.EventEmitter([sink2], heartbeat_s=3600))
    sim2 = Composite({'state': _two_increasers()}, core=allocate_core())
    for _ in range(4):
        sim2.run(1.0)
    sim2._run_emitted_at = None          # force the next run to emit
    sim2.run(1.0)
    ends = [e for e in _run_events(sink2) if e['event'] == 'run.end']
    assert len(ends) == 2
    folded = ends[-1]['payload']
    # runs 2..5: the three suppressed plus the one that emitted
    assert folded['runs'] == 4
    assert folded['total'] >= folded['process_time'] >= 0.0
    assert folded['ticks'] >= 4


def test_first_run_always_emits_even_with_a_long_heartbeat():
    sink = _ListSink()
    events.set_emitter(events.EventEmitter([sink], heartbeat_s=86400))
    sim = Composite({'state': _two_increasers()}, core=allocate_core())
    sim.run(1.0)
    assert [e['event'] for e in _run_events(sink)] == ['run.start', 'run.end']


def test_a_failing_run_always_reports_even_when_rate_limited():
    """The rate limit must never swallow a failure."""
    sink = _ListSink()
    events.set_emitter(events.EventEmitter([sink], heartbeat_s=3600))
    core = allocate_core()
    sim = Composite({'state': _two_increasers()}, core=core)
    sim.run(1.0)                                   # first pair emits
    n_before = len(_run_events(sink))
    boom = Composite({'state': _boom_state(at=0.0)}, core=core)
    boom._run_emitted_at = sim._run_emitted_at     # pretend it is inside the window
    boom._runs_folded = 2
    with pytest.raises(ZeroDivisionError):
        boom.run(3.0)
    ends = [e for e in _run_events(sink)[n_before:] if e['event'] == 'run.end']
    assert len(ends) == 1
    assert ends[0]['level'] == 'error'
    assert ends[0]['payload']['status'] == 'error'
    # unbalanced by design: the error overrode a suppressed start
    assert ends[0]['payload']['start_suppressed'] is True
    assert ends[0]['payload']['runs'] == 3


def test_rate_limit_is_per_composite_not_global():
    """Two Composites each get their own first-run pair."""
    sink = _ListSink()
    events.set_emitter(events.EventEmitter([sink], heartbeat_s=3600))
    core = allocate_core()
    a = Composite({'state': _two_increasers()}, core=core)
    b = Composite({'state': _two_increasers()}, core=core)
    a.run(1.0)
    b.run(1.0)
    assert [e['event'] for e in _run_events(sink)] == [
        'run.start', 'run.end', 'run.start', 'run.end']


def test_rate_limit_does_not_change_the_simulation():
    """The invariant this whole module protects, for the throttled path too."""
    core = allocate_core()
    events.set_emitter(None)
    quiet = Composite({'state': _two_increasers()}, core=core)
    for _ in range(5):
        quiet.run(1.0)

    sink = _ListSink()
    events.set_emitter(events.EventEmitter([sink], heartbeat_s=3600))
    loud = Composite({'state': _two_increasers()}, core=allocate_core())
    for _ in range(5):
        loud.run(1.0)
    assert loud.state['level'] == quiet.state['level']


def test_file_sink_path_fields_give_each_process_its_own_file(tmp_path, monkeypatch):
    """``{source}``/``{pid}``/``{host}`` in a file sink's path: one file per writing process, since concurrent
    appends to one file are unsafe on network filesystems."""
    import os
    import socket

    monkeypatch.delenv('PBG_EVENT_SOURCE', raising=False)
    sink = events.resolve_sink(f'file:{tmp_path}/engine-{{source}}.jsonl')
    assert sink.path == f'{tmp_path}/engine-{socket.gethostname()}-{os.getpid()}.jsonl'
    sink.emit({'event': 'a'})
    sink.close()
    assert json.loads((tmp_path / os.path.basename(sink.path)).read_text())['event'] == 'a'

    monkeypatch.setenv('PBG_EVENT_SOURCE', 'worker/7')
    named = events.resolve_sink(f'file:{tmp_path}/e-{{source}}-{{pid}}.jsonl')
    assert named.path == f'{tmp_path}/e-worker_7-{os.getpid()}.jsonl'  # a separator cannot leave the directory
    named.close()

    plain = events.resolve_sink(f'file:{tmp_path}/plain.jsonl')
    assert plain.path == f'{tmp_path}/plain.jsonl'
    plain.close()


@pytest.mark.skipif(not hasattr(__import__('os'), 'fork'), reason='needs fork')
def test_a_forked_child_writes_its_own_file(tmp_path, monkeypatch):
    import os

    monkeypatch.delenv('PBG_EVENT_SOURCE', raising=False)
    sink = events.FileSink(f'{tmp_path}/e-{{pid}}.jsonl')
    sink.emit({'event': 'parent'})
    child = os.fork()
    if child == 0:  # pragma: no cover - runs in the child
        try:
            sink.emit({'event': 'child'})
            sink.flush()
        finally:
            os._exit(0)
    os.waitpid(child, 0)
    sink.emit({'event': 'parent-again'})
    sink.close()
    files = {p.name: [json.loads(line)['event'] for line in p.read_text().splitlines()] for p in tmp_path.iterdir()}
    assert files[f'e-{os.getpid()}.jsonl'] == ['parent', 'parent-again']
    assert files[f'e-{child}.jsonl'] == ['child']


class _StaleProbe(Step):
    """Minimal top-level step for the stale-queued-step regression below."""
    def inputs(self): return {'x': 'float'}
    def outputs(self): return {'y': 'float'}
    def update(self, state): return {'y': state['x'] * 2.0}


def test_run_steps_skips_step_removed_mid_cascade():
    """Regression: a step queued in the step cascade whose agent was removed
    by an earlier structural step in the SAME cascade (a division emits
    ``_remove`` on the mother) must be SKIPPED, not crash viewing a path that
    no longer resolves.

    Before the fix, ``run_steps`` called ``core.view`` on the stale path and
    hit ``AttributeError: 'NoneType' object has no attribute 'get'`` —
    ``traverse`` returns ``None`` for a path no longer in state. vEcoli
    multi-generation runs crashed on the first emergent division in rich
    medium for exactly this reason: ``agents/0/division`` removed the mother
    while ``agents/0/shape_step`` was still queued in ``to_run``.
    """
    events.set_emitter(None)
    core = allocate_core()
    core.register_link('_StaleProbe', _StaleProbe)
    composite = Composite({'state': {'agents': {'0': {
        'x': 1.0, 'y': 0.0,
        'probe': {'_type': 'step', 'address': 'local:_StaleProbe', 'config': {},
                  'inputs': {'x': ['x']}, 'outputs': {'y': ['y']}}}}}}, core=core)
    step_path = ('agents', '0', 'probe')
    assert step_path in composite.step_paths            # step registered
    composite.run_steps([step_path])                    # baseline: runs
    assert composite.state['agents']['0']['y'] == 2.0

    # The mother agent is removed mid-cascade (as a division's _remove does)
    # while its probe step is still referenced by the step batch.
    del composite.state['agents']['0']
    composite.run_steps([step_path])                    # must not raise
    assert composite.state['agents'] == {}
